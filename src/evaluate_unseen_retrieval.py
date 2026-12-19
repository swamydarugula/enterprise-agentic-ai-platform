
from pathlib import Path
from sentence_transformers import SentenceTransformer

from policy_retriever import load_policy, chunk_policy

from semantic_retriever import (
    MODEL_NAME,
    build_vector_store,
    semantic_search,
)

from evaluate_retrieval import (
    expand_query,
    hybrid_search,
)


def main():

    project_root = Path(__file__).resolve().parent.parent
    policy_path = project_root / "docs" / "invoice_policy.txt"

    chunks = chunk_policy(load_policy(policy_path))

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)
    collection = build_vector_store(model, chunks)

    test_cases = [
        (
            "Can an invoice worth $800 be approved automatically?",
            "Approval Thresholds"
        ),
        (
            "Who approves an invoice worth $5000?",
            "Approval Thresholds"
        ),
        (
            "Who is responsible for approving invoices above $10000?",
            "Approval Thresholds"
        ),
        (
            "Can we process invoices in Japanese yen?",
            "Supported Currencies"
        ),
        (
            "How many days are allowed to pay a supplier?",
            "Payment Terms"
        ),
        (
            "What if the same invoice is submitted twice?",
            "Duplicate Prevention"
        ),
        (
            "Which fields are mandatory on an invoice?",
            "Invoice Requirements"
        ),
        (
            "How should subtotal and tax reconcile with the final amount?",
            "Financial Validation"
        ),
        (
            "What should happen if an invoice has incorrect amounts?",
            "Exception Handling"
        ),
        (
            "Does the company accept invoices in British pounds?",
            "Supported Currencies"
        ),
    ]

    baseline_hits = 0
    semantic_hits = 0
    hybrid_hits = 0

    print("\nUNSEEN RAG RETRIEVAL EVALUATION")
    print("=" * 60)

    for query, expected in test_cases:

        baseline_docs = semantic_search(
            model, collection, query, top_k=2
        )["documents"][0]

        semantic_docs = semantic_search(
            model,
            collection,
            expand_query(query),
            top_k=2
        )["documents"][0]

        hybrid_docs = hybrid_search(
            model, collection, chunks, query
        )

        baseline_passed = any(
            expected.lower() in doc.lower()
            for doc in baseline_docs
        )

        semantic_passed = any(
            expected.lower() in doc.lower()
            for doc in semantic_docs
        )

        hybrid_passed = any(
            expected.lower() in doc.lower()
            for doc in hybrid_docs
        )

        baseline_hits += int(baseline_passed)
        semantic_hits += int(semantic_passed)
        hybrid_hits += int(hybrid_passed)

        print(f"\nQuery: {query}")
        print(f"Expected: {expected}")

        print("Original Semantic:",
              "PASSED" if baseline_passed else "FAILED")

        print("Expanded Semantic:",
              "PASSED" if semantic_passed else "FAILED")

        print("Hybrid:",
              "PASSED" if hybrid_passed else "FAILED")

    total = len(test_cases)

    print("\n" + "=" * 60)
    print("FINAL GENERALIZATION RESULTS")

    print(
        f"Original Semantic Hit@2: "
        f"{baseline_hits}/{total} "
        f"({baseline_hits / total:.0%})"
    )

    print(
        f"Expanded Semantic Hit@2: "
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
