
import math
from app.embeddings.client import EmbeddingClient


# ============================================================
# 1. INITIALIZE EMBEDDING CLIENT
# ============================================================

client = EmbeddingClient()


# ============================================================
# 2. KNOWLEDGE BASE
# ============================================================

documents = [
    {
        "id": 1,
        "text": (
            "To reset your password, visit account settings and "
            "select forgot password."
        ),
    },
    {
        "id": 2,
        "text": "PostgreSQL is a relational database management system.",
    },
    {
        "id": 3,
        "text": (
            "Python is widely used for machine learning and "
            "artificial intelligence."
        ),
    },
    {
        "id": 4,
        "text": (
            "Account recovery allows users to regain access "
            "to their accounts."
        ),
    },
    {
        "id": 5,
        "text": "Docker packages applications into portable containers.",
    },
    {
        "id": 6,
        "text": "A database index improves the speed of data retrieval.",
    },
]


# ============================================================
# 3. COSINE SIMILARITY
# ============================================================

def cosine_similarity(vector_a, vector_b):

    # Both vectors must have the same dimensions.
    if len(vector_a) != len(vector_b):
        raise ValueError(
            f"Dimension mismatch: {len(vector_a)} vs {len(vector_b)}"
        )

    # Dot product
    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    # Magnitude of vector A
    magnitude_a = math.sqrt(
        sum(a * a for a in vector_a)
    )

    # Magnitude of vector B
    magnitude_b = math.sqrt(
        sum(b * b for b in vector_b)
    )

    # Avoid division by zero
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# ============================================================
# 4. GENERATE DOCUMENT EMBEDDINGS
# ============================================================

document_texts = [
    "search_document: " + doc["text"]
    for doc in documents
]

document_vectors = client.embed(document_texts)


# ============================================================
# 5. INSPECT DOCUMENT EMBEDDINGS
# ============================================================

print("=" * 60)
print("DOCUMENT EMBEDDING INFORMATION")
print("=" * 60)

print(f"Total documents embedded: {len(document_vectors)}")

print(
    f"Actual embedding dimension: "
    f"{len(document_vectors[0])}"
)

print(
    "First 5 values (Doc 1):",
    [round(v, 4) for v in document_vectors[0][:5]]
)

print("=" * 60)


# ============================================================
# 6. TEST QUERIES AND EXPECTED RELEVANT DOCUMENTS
# ============================================================

test_queries = [
    {
        "query": "How can I regain access to my account?",
        "expected_ids": [1, 4],
    },
    {
        "query": "I forgot my login credentials.",
        "expected_ids": [1],
    },
    {
        "query": "Explain relational database systems",
        "expected_ids": [2],
    },
    {
        "query": "How can I package software into containers?",
        "expected_ids": [5],
    },
    {
        "query": "How can database searches become faster?",
        "expected_ids": [6],
    },
]


# ============================================================
# 7. GENERATE QUERY EMBEDDINGS
# ============================================================

query_texts = [
    "search_query: " + item["query"]
    for item in test_queries
]

query_vectors = client.embed(query_texts)


# ============================================================
# 8. RETRIEVE AND RANK DOCUMENTS
# ============================================================

hits = 0

for item, query_vector in zip(test_queries, query_vectors):

    query = item["query"]

    # Convert expected IDs into a set.
    expected_ids = set(item["expected_ids"])

    scored_docs = []

    # Calculate similarity with every document.
    for document, document_vector in zip(
        documents, document_vectors
    ):

        score = cosine_similarity(
            query_vector,
            document_vector
        )

        scored_docs.append({
            "id": document["id"],
            "text": document["text"],
            "score": score,
        })

    # Sort by similarity, highest first.
    scored_docs.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    # Select the top 3 documents.
    top_3 = scored_docs[:3]

    top_3_ids = [
        doc["id"] for doc in top_3
    ]

    # Hit@3: at least one relevant document in top 3.
    is_hit = bool(
        expected_ids.intersection(top_3_ids)
    )

    if is_hit:
        hits += 1

    # ========================================================
    # 9. DISPLAY RESULTS
    # ========================================================

    print(f"\nUSER QUERY: {query}")

    print(f"Expected Document IDs: {sorted(expected_ids)}")

    print(f"Retrieved Document IDs: {top_3_ids}")

    print(f"Hit@3: {'YES' if is_hit else 'NO'}")

    print("\nTOP 3 SEARCH RESULTS:")

    for rank, result in enumerate(top_3, start=1):

        print(
            f"#{rank} | "
            f"Doc ID: {result['id']} | "
            f"Similarity: {result['score']:.4f}"
        )

        print(f"Text: {result['text']}")

    print("-" * 60)


# ============================================================
# 10. FINAL EVALUATION
# ============================================================

total_queries = len(test_queries)

hit_at_3 = hits / total_queries

print("\n" + "=" * 60)
print("FINAL RETRIEVAL EVALUATION")
print("=" * 60)

print(f"Total Queries: {total_queries}")
print(f"Successful Hits: {hits}")
print(f"Failed Hits: {total_queries - hits}")

print(f"FINAL HIT@3 SCORE: {hits}/{total_queries}")

print(f"FINAL HIT@3 PERCENTAGE: {hit_at_3:.2%}")

print("=" * 60)
