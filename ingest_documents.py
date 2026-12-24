
import getpass
import psycopg

from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from app.embeddings.client import EmbeddingClient


# =====================================================
# 1. DOCUMENTS
# =====================================================

documents = [
    {
        "id": 1,
        "text": (
            "To reset your password, visit account settings "
            "and select forgot password."
        ),
    },
    {
        "id": 2,
        "text": "PostgreSQL is a relational database management system.",
    },
    {
        "id": 3,
        "text": (
            "Python is widely used for machine learning "
            "and artificial intelligence."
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


# =====================================================
# 2. GENERATE DOCUMENT EMBEDDINGS
# =====================================================

client = EmbeddingClient()

document_texts = [
    "search_document: " + doc["text"]
    for doc in documents
]

print("Generating document embeddings...")

document_vectors = client.embed(document_texts)

if len(document_vectors) != len(documents):
    raise RuntimeError("Document and embedding counts do not match.")

if any(len(vector) != 768 for vector in document_vectors):
    raise ValueError("Expected 768-dimensional embeddings.")

print(f"Generated {len(document_vectors)} embeddings.")
print(f"Embedding dimension: {len(document_vectors[0])}")


# =====================================================
# 3. DATABASE CONNECTION
# =====================================================

password = getpass.getpass("Enter PostgreSQL password: ")

conn = psycopg.connect(
    host="localhost",
    port=5432,
    dbname="postgres",  # Must match SELECT current_database()
    user="postgres",
    password=password
)

print("Connected to PostgreSQL.")

try:
    # Register PostgreSQL vector type with psycopg.
    register_vector(conn)

    # =================================================
    # 4. INSERT DOCUMENTS AND EMBEDDINGS
    # =================================================

    with conn.cursor() as cursor:
        cursor.execute("""
        CREATE EXTENSION IF NOT EXISTS vector;
        """)

        for document, vector in zip(documents, document_vectors):

            metadata = {
                "document_id": document["id"],
                "source": "day2_dummy_knowledge_base"
            }

            cursor.execute(
                """
                INSERT INTO documents (
                    id,
                    content,
                    metadata,
                    embedding
                )
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id)
                DO UPDATE SET
                    content = EXCLUDED.content,
                    metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding;
                """,
                (
                    document["id"],
                    document["text"],
                    Jsonb(metadata),
                    vector
                )
            )

        cursor.execute("""
            SELECT setval(
                pg_get_serial_sequence('documents', 'id'),
                COALESCE((SELECT MAX(id) FROM documents), 1),
                true
            );
        """)

    conn.commit()

    print("\nSuccessfully inserted/updated documents!")

finally:
    conn.close()

print("Database connection closed.")
