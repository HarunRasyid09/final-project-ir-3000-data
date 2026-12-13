import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Pencarian Berita Berbahasa Indonesia",
    page_icon="📰",
    layout="wide",
)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@st.cache_data
def load_korpus():
    df = pd.read_csv(
        "korpus_berita_3000_preprocessing.csv", sep=";", encoding="utf-8-sig"
    )
    for col in ["judul", "isi", "rubrik", "url"]:
        df[col] = df[col].fillna("").astype(str)
    return df


@st.cache_resource
def load_indeks():
    with open("bm25_3000.pkl", "rb") as f:
        bm25 = pickle.load(f)
    embeddings = np.load("embeddings_3000.npy")
    model = SentenceTransformer(MODEL_NAME)
    return bm25, embeddings, model


df = load_korpus()
bm25, doc_embeddings, model = load_indeks()

st.title("Pencarian Berita Berbahasa Indonesia")
st.caption("3.000 berita Antara News · Pencarian hibrid BM25 + Dense (RRF)")

query = st.text_input(
    "Masukkan Kueri Pencarian Berita:",
    placeholder="Contoh: umkm, surabaya, ekonomi digital...",
)
top_k = st.slider("Jumlah Hasil Dokumen Teratas (Top-K):", 1, 10, 5)
rrf_k = 60

if st.button("Cari Berita") or query:
    q_clean = query.strip()
    if not q_clean:
        st.warning("Silakan masukkan kata kunci atau kueri terlebih dahulu.")
    else:
        q_tokens = q_clean.lower().split()
        bm25_scores = bm25.get_scores(q_tokens)
        bm25_ranks = np.argsort(-bm25_scores)

        q_emb = model.encode([q_clean], normalize_embeddings=True)[0]
        dense_scores = doc_embeddings @ q_emb
        dense_ranks = np.argsort(-dense_scores)

        rrf_scores = np.zeros(len(df), dtype=np.float32)
        for rank, idx in enumerate(bm25_ranks):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(dense_ranks):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)

        top_idx = np.argsort(-rrf_scores)[:top_k]
        st.success(f"Ditemukan {len(top_idx)} berita teratas!")

        for posisi, idx in enumerate(top_idx, start=1):
            row = df.iloc[idx]
            st.markdown(f"### Peringkat {posisi} (Skor RRF: `{rrf_scores[idx]:.4f}`)")
            st.write(f"**ID Dokumen:** {row['id_dokumen']} | **Rubrik:** {row['rubrik']}")
            st.write(f"**Judul:** {row['judul']}")
            if row["url"]:
                st.write(f"**URL:** {row['url']}")
            with st.expander("Lihat cuplikan isi berita"):
                st.write(row["isi"][:600] + ("..." if len(row["isi"]) > 600 else ""))
            st.divider()