from typing import Dict, Iterable, List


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
