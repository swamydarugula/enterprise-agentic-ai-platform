
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from policy_retriever import load_policy, chunk_policy


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def create_embeddings(model, documents):
    return model.encode(
        documents,
        normalize_embeddings=True
    ).tolist()


def build_vector_store(model, chunks):
    client = chromadb.EphemeralClient()

    collection = client.create_collection(
        name="invoice_policies",
        embedding_function=None
    )

    embeddings = create_embeddings(model, chunks)

    collection.add(
        ids=[
            f"policy_{i}"
            for i in range(len(chunks))
        ],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[
            {
                "source": "invoice_policy.txt",
                "chunk_id": i
            }
            for i in range(len(chunks))
        ]
    )

    return collection


def semantic_search(model, collection, query, top_k=2):
    query_embedding = create_embeddings(
        model, [query]
    )

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    return results


def main():
    print("=" * 50)
    print("ENTERPRISE AGENTIC AI PLATFORM")
    print("Level 2: Semantic Retrieval Engine")
    print("=" * 50)

    project_root = Path(__file__).resolve().parent.parent

    policy_path = (
        project_root / "docs" / "invoice_policy.txt"
    )

    policy_text = load_policy(policy_path)
    chunks = chunk_policy(policy_text)

    if not chunks:
        raise ValueError("No policy chunks found.")

    print(f"\nPolicy chunks loaded: {len(chunks)}")

    print("\nLoading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully.")

    collection = build_vector_store(model, chunks)

    print(f"Documents indexed: {collection.count()}")

    query = "Who must authorize a high-value bill?"

    print(f"\nQuery: {query}")

    results = semantic_search(
        model, collection, query
    )

    documents = results["documents"][0]
    distances = results["distances"][0]

    for i, document in enumerate(documents):
        print(f"\nRetrieved Policy {i + 1}:")
        print(document)
        print(f"Vector distance: {distances[i]:.4f}")


if __name__ == "__main__":
    main()
