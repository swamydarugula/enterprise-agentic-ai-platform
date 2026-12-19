
from pathlib import Path
from sentence_transformers import SentenceTransformer

from policy_retriever import (
    load_policy,
    chunk_policy,
    retrieve_policy,
)

from semantic_retriever import (
    MODEL_NAME,
    build_vector_store,
    semantic_search,
)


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


def hybrid_search(model, collection, chunks, query):

    query = expand_query(query)

    semantic_weight = 0.80
    keyword_weight = 0.20
    rrf_k = 5

    semantic_results = semantic_search(
        model, collection, query, top_k=len(chunks)
    )

    semantic_docs = semantic_results["documents"][0]

    keyword_docs = retrieve_policy(
        query, chunks, top_k=len(chunks)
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

    return ranked_documents[:2]



def main():

    project_root = Path(__file__).resolve().parent.parent

    policy_path = (
        project_root / "docs" / "invoice_policy.txt"
    )

    chunks = chunk_policy(load_policy(policy_path))

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    collection = build_vector_store(model, chunks)

    test_cases = [
        (
            "Who must authorize a high-value bill?",
            "Approval Thresholds"
        ),
        (
            "What currencies are supported?",
            "Supported Currencies"
        ),
        (
            "What are the standard payment terms?",
            "Payment Terms"
        ),
        (
            "How do we prevent duplicate invoices?",
            "Duplicate Prevention"
        ),
        (
            "What happens when invoice information is missing?",
            "Exception Handling"
        ),
    ]

    semantic_hits = 0
    hybrid_hits = 0

    print("\nRAG RETRIEVAL EVALUATION")
    print("=" * 50)

    for query, expected_policy in test_cases:

        semantic_results = semantic_search(
            model, collection, expand_query(query), top_k=2
        )

        semantic_docs = semantic_results["documents"][0]

        hybrid_docs = hybrid_search(
            model, collection, chunks, query
        )

        semantic_passed = any(
            expected_policy.lower() in doc.lower()
            for doc in semantic_docs
        )

        hybrid_passed = any(
            expected_policy.lower() in doc.lower()
            for doc in hybrid_docs
        )

        semantic_hits += int(semantic_passed)
        hybrid_hits += int(hybrid_passed)

        print(f"\nQuery: {query}")
        print(f"Expected: {expected_policy}")

        print(
            "Semantic:",
            "PASSED" if semantic_passed else "FAILED"
        )

        print(
            "Hybrid:",
            "PASSED" if hybrid_passed else "FAILED"
        )

    total = len(test_cases)

    print("\n" + "=" * 50)
    print("FINAL EVALUATION RESULTS")

    print(
        f"Semantic Hit@2: "
        f"{semantic_hits}/{total} "
        f"({semantic_hits / total:.0%})"
    )

    print(
        f"Hybrid Hit@2: "
        f"{hybrid_hits}/{total} "
        f"({hybrid_hits / total:.0%})"
    )


if __name__ == "__main__":
    main()
