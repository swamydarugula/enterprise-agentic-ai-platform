
import re
from pathlib import Path


def load_policy(file_path: Path) -> str:
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Policy file not found: {file_path}"
        )

    return file_path.read_text(encoding="utf-8")


def chunk_policy(text: str) -> list[str]:
    chunks = re.split(r"(?m)^\s*(?=\d+\.\s)", text)

    return [
        chunk.strip()
        for chunk in chunks
        if chunk.strip()
    ]


def retrieve_policy(
    query: str,
    chunks: list[str],
    top_k: int = 2
) -> list[str]:

    query_words = set(re.findall(r"\w+", query.lower()))
    scored_chunks = []

    for chunk in chunks:
        chunk_words = set(
            re.findall(r"\w+", chunk.lower())
        )

        score = len(query_words.intersection(chunk_words))

        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        chunk
        for score, chunk in scored_chunks[:top_k]
    ]


def main():
    project_root = Path(__file__).resolve().parent.parent
    policy_path = project_root / "docs" / "invoice_policy.txt"

    policy_text = load_policy(policy_path)
    chunks = chunk_policy(policy_text)

    print("=" * 50)
    print("ENTERPRISE AGENTIC AI PLATFORM")
    print("Level 2: Policy Retrieval Engine")
    print("=" * 50)

    print(f"\nPolicy loaded successfully.")
    print(f"Total document chunks: {len(chunks)}")

    query = "invoice approval thresholds"

    print(f"\nQuery: {query}")

    results = retrieve_policy(query, chunks)

    for index, result in enumerate(results, start=1):
        print(f"\nRetrieved Policy {index}:")
        print(result)


if __name__ == "__main__":
    main()
