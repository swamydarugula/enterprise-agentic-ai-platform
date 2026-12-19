from policy_retriever import retrieve_policy
from semantic_retriever import semantic_search


def expand_query(query):
    synonyms = {
        "authorize": "approval approve authorization",
        "bill": "invoice",
        "high-value": "amount thresholds manager",
        "payment": "settlement",
        "duplicate": "repeated",
        "missing": "incomplete"
    }

    expanded_query = query

    for term, expansion in synonyms.items():
        if term in query.lower():
            expanded_query += " " + expansion

    return expanded_query


def hybrid_search(
    model,
    collection,
    chunks,
    query,
    top_k=2
):
    if not chunks or top_k <= 0:
        return []

    expanded_query = expand_query(query)

    semantic_weight = 0.80
    keyword_weight = 0.20
    rrf_k = 5

    semantic_results = semantic_search(
        model,
        collection,
        expanded_query,
        top_k=len(chunks)
    )

    semantic_docs = semantic_results["documents"][0]
    metadata = semantic_results["metadatas"][0]

    metadata_map = dict(zip(semantic_docs, metadata))

    keyword_docs = retrieve_policy(
        expanded_query,
        chunks,
        top_k=len(chunks)
    )

    scores = {}

    for rank, document in enumerate(semantic_docs, 1):
        scores[document] = (
            semantic_weight / (rrf_k + rank)
        )

    for rank, document in enumerate(keyword_docs, 1):
        scores[document] = (
            scores.get(document, 0)
            + keyword_weight / (rrf_k + rank)
        )

    ranked_documents = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    results = []

    for document in ranked_documents[:top_k]:

        source_metadata = metadata_map.get(document, {})

        results.append({
            "document": document,
            "source": source_metadata.get(
                "source", "invoice_policy.txt"
            ),
            "chunk_id": source_metadata.get(
                "chunk_id", chunks.index(document)
            ),
            "hybrid_score": round(scores[document], 6)
        })

    return results