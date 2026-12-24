
import getpass
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from app.embeddings.client import EmbeddingClient


# 1. Generate ONLY the query embedding
client = EmbeddingClient()

query = "How can I regain access to my account?"

query_vector =Vector( client.embed(
    ["search_query: " + query]
)[0])


# 2. Connect to PostgreSQL
password = getpass.getpass("PostgreSQL password: ")

conn = psycopg.connect(
    host="localhost",
    port=5432,
    dbname="postgres",
    user="postgres",
    password=password
)

try:
    register_vector(conn)

    # 3. Retrieve top 3 similar documents using SQL
    with conn.cursor() as cursor:

        cursor.execute(
            """
            SELECT
                id,
                content,
                1 - (embedding <=> %s) AS similarity
            FROM documents
            ORDER BY embedding <=> %s
            LIMIT 3;
            """,
            (query_vector, query_vector)
        )

        results = cursor.fetchall()

    # 4. Display results
    print("\nUSER QUERY:", query)
    print("\nTOP 3 RESULTS:")

    for rank, result in enumerate(results, start=1):

        doc_id, content, similarity = result

        print(f"\n#{rank} | Document ID: {doc_id}")
        print(f"Similarity: {similarity:.4f}")
        print(f"Content: {content}")

finally:
    conn.close()
