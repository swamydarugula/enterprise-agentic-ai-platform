import time
import json
from pathlib import Path

from rag_engine import RAGEngine


TEST_CASES = [
    {
        "question": "Can an invoice worth $800 be approved automatically?",
        "expected": ["automatic", "automated"],
    },
    {
        "question": "Who must approve an invoice worth $5000?",
        "expected": ["manager"],
    },
    {
        "question": "Who must approve an invoice worth $15000?",
        "expected": ["finance director"],
    },
    {
        "question": "Does the company accept Japanese yen?",
        "expected": ["not accepted", "not supported", "not accept", "unsupported"],
    },
    {
        "question": "What are the standard payment terms?",
        "expected": ["30"],
    },
    {
        "question": "What happens if an invoice is submitted twice?",
        "expected": ["investigat"],
    },
    {
        "question": "What happens when invoice information is missing?",
        "expected": ["human review"],
    },
    {
        "question": "What is the company's employee vacation policy?",
        "expected": ["human review", "insufficient"],
    },
]


def main():

    print("=" * 60)
    print("ENTERPRISE AGENTIC AI PLATFORM")
    print("LLM RESPONSE EVALUATION")
    print("=" * 60)

    engine = RAGEngine()

    results = []

    for index, test in enumerate(TEST_CASES, start=1):

        question = test["question"]

        start_time = time.perf_counter()

        answer = engine.generate_answer(question)

        latency = time.perf_counter() - start_time

        answer_lower = answer.lower()

        keyword_match = any(
            keyword in answer_lower
            for keyword in test["expected"]
        )

        citation_present = (
            "invoice_policy.txt" in answer_lower
        )

        result = {
            "question": question,
            "answer": answer,
            "keyword_match": keyword_match,
            "citation_present": citation_present,
            "latency_seconds": round(latency, 2)
        }

        results.append(result)

        print(f"\nTEST {index}")
        print(f"Question: {question}")
        print(f"Answer: {answer}")
        print(f"Keyword match: {keyword_match}")
        print(f"Citation present: {citation_present}")
        print(f"Latency: {latency:.2f} seconds")
        print("-" * 60)

    total = len(results)

    matched = sum(
        r["keyword_match"] for r in results
    )

    cited = sum(
        r["citation_present"] for r in results
    )

    avg_latency = sum(
        r["latency_seconds"] for r in results
    ) / total

    print("\nFINAL EVALUATION RESULTS")
    print("=" * 60)

    print(
        f"Keyword Match Rate: "
        f"{matched}/{total} ({matched / total:.0%})"
    )

    print(
        f"Citation Presence Rate: "
        f"{cited}/{total} ({cited / total:.0%})"
    )

    print(
        f"Average Latency: {avg_latency:.2f} seconds"
    )

    output_path = (
        Path(__file__).resolve().parent.parent
        / "docs"
        / "rag_evaluation_results.json"
    )

    output_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8"
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()