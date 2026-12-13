import json
import os
import pickle
import time
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
KORPUS_PATH = "korpus_berita_3000_preprocessing.csv"
BM25_PATH = "bm25_3000.pkl"
EMB_PATH = "embeddings_3000.npy"
QRELS_PATH = "relevance_judgement_20.json"

KUERI_20 = [
    "surabaya",
    "ekonomi digital",
    "banjir",
    "timnas sepak bola",
    "kecerdasan buatan",
    "umkm",
    "inflasi pangan",
    "pemilu",
    "kpk",
    "ikn nusantara",
    "transformasi digital",
    "stunting",
    "energi terbarukan",
    "suku bunga bank indonesia",
    "gempa bumi",
    "piala dunia",
    "hak cipta",
    "transportasi umum",
    "ketahanan pangan",
    "keamanan siber",
]


def compute_reciprocal_rank(ranked_doc_ids: List[int], relevant_doc_ids: Iterable[int]) -> float:
    relevant_set = set(relevant_doc_ids)
    if not relevant_set:
        return 0.0
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def compute_average_precision(ranked_doc_ids: List[int], relevant_doc_ids: Iterable[int]) -> float:
    relevant_set = set(relevant_doc_ids)
    if not relevant_set:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_set:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant_set)


def evaluate_rankings(
    results_by_query: Dict[str, List[int]],
    relevant_by_query: Dict[str, Iterable[int]],
) -> Dict[str, float]:
    queries = list(relevant_by_query.keys())
    if not queries:
        return {"MRR": 0.0, "MAP": 0.0}
    rr_scores = [compute_reciprocal_rank(results_by_query.get(q, []), relevant_by_query[q]) for q in queries]
    ap_scores = [compute_average_precision(results_by_query.get(q, []), relevant_by_query[q]) for q in queries]
    return {
        "MRR": sum(rr_scores) / len(rr_scores),
        "MAP": sum(ap_scores) / len(ap_scores),
    }


def bangun_kandidat_pooling(
    df: pd.DataFrame,
    bm25,
    model: SentenceTransformer,
    doc_embeddings: np.ndarray,
    queries: List[str],
    top_pool: int = 15,
    rrf_k: int = 60,
) -> Dict[str, List[int]]:
    pools: Dict[str, List[int]] = {}
    for q in queries:
        q_tokens = q.lower().split()
        bm25_ranks = np.argsort(-bm25.get_scores(q_tokens))

        q_emb = model.encode([q], normalize_embeddings=True)[0]
        dense_ranks = np.argsort(-(doc_embeddings @ q_emb))

        rrf_scores = np.zeros(len(df), dtype=np.float32)
        for rank, idx in enumerate(bm25_ranks):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(dense_ranks):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)
        rrf_ranks = np.argsort(-rrf_scores)

        kandidat_ids: List[int] = []
        for urutan in (bm25_ranks[:top_pool], dense_ranks[:top_pool], rrf_ranks[:top_pool]):
            for idx in urutan:
                doc_id = int(df.iloc[idx]["id_dokumen"])
                if doc_id not in kandidat_ids:
                    kandidat_ids.append(doc_id)
        pools[q] = kandidat_ids
    return pools


def siapkan_relevance_judgement(
    df: pd.DataFrame,
    bm25,
    model: SentenceTransformer,
    doc_embeddings: np.ndarray,
    queries: List[str],
    qrels_path: str = QRELS_PATH,
) -> Dict[str, List[int]]:
    if os.path.exists(qrels_path):
        with open(qrels_path, "r", encoding="utf-8") as f:
            return json.load(f)

    pools = bangun_kandidat_pooling(df, bm25, model, doc_embeddings, queries, top_pool=15)
    df_indexed = df.set_index("id_dokumen")
    qrels: Dict[str, List[int]] = {}

    for q in queries:
        tokens = [t for t in q.lower().split() if len(t) > 2] or [q.lower()]
        relevan_ids: List[int] = []
        for doc_id in pools[q]:
            row = df_indexed.loc[doc_id]
            teks = f"{row['judul']} {row['isi']}".lower()
            if any(tok in teks for tok in tokens):
                relevan_ids.append(int(doc_id))
        qrels[q] = relevan_ids

    with open(qrels_path, "w", encoding="utf-8") as f:
        json.dump(qrels, f, indent=2, ensure_ascii=False)
    return qrels


def ambil_ranking_metode(
    df: pd.DataFrame,
    bm25,
    model: SentenceTransformer,
    doc_embeddings: np.ndarray,
    query: str,
    metode: str = "rrf",
    top_k: int = 20,
    rrf_k: int = 60,
) -> List[int]:
    q_tokens = query.lower().split()
    bm25_scores = bm25.get_scores(q_tokens)
    bm25_ranks = np.argsort(-bm25_scores)

    q_emb = model.encode([query], normalize_embeddings=True)[0]
    dense_scores = doc_embeddings @ q_emb
    dense_ranks = np.argsort(-dense_scores)

    if metode == "bm25":
        order = bm25_ranks[:top_k]
    elif metode == "dense":
        order = dense_ranks[:top_k]
    else:
        rrf_scores = np.zeros(len(df), dtype=np.float32)
        for rank, idx in enumerate(bm25_ranks):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(dense_ranks):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)
        order = np.argsort(-rrf_scores)[:top_k]

    return [int(x) for x in df.iloc[order]["id_dokumen"].tolist()]


def main():
    df = pd.read_csv(KORPUS_PATH, sep=";", encoding="utf-8-sig")
    for col in ["judul", "isi", "rubrik"]:
        df[col] = df[col].fillna("").astype(str)

    with open(BM25_PATH, "rb") as f:
        bm25 = pickle.load(f)
    doc_embeddings = np.load(EMB_PATH)
    model = SentenceTransformer(MODEL_NAME)

    qrels = siapkan_relevance_judgement(df, bm25, model, doc_embeddings, KUERI_20)

    print(f"Evaluasi {len(KUERI_20)} kueri pada {len(df)} dokumen (top-20)\n")
    for metode in ["bm25", "dense", "rrf"]:
        results_by_query: Dict[str, List[int]] = {}
        t0 = time.perf_counter()
        for q in KUERI_20:
            results_by_query[q] = ambil_ranking_metode(
                df, bm25, model, doc_embeddings, q, metode=metode, top_k=20
            )
        elapsed_ms = ((time.perf_counter() - t0) / len(KUERI_20)) * 1000.0
        scores = evaluate_rankings(results_by_query, qrels)
        print(
            f"[{metode.upper():5s}] MRR@20: {scores['MRR']:.4f} | "
            f"MAP@20: {scores['MAP']:.4f} | Rata-rata waktu: {elapsed_ms:.2f} ms/kueri"
        )


if __name__ == "__main__":
    main()