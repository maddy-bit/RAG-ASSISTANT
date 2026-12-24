
import getpass
import psycopg

from pgvector import Vector
from pgvector.psycopg import register_vector

from app.embeddings.client import EmbeddingClient
from app.retrieval.reranker import Reranker

# =====================================================
# 1. CONFIGURATION
# =====================================================
INITIAL_K=10

FINAL_TOP_K = 3
RRF_K = 60

client = EmbeddingClient()

reranker=Reranker()
# =====================================================
# 2. SEMANTIC SEARCH
# =====================================================

def semantic_search(cursor, query_vector):

    cursor.execute(
        """
        SELECT
            id,
            content,
            1 - (embedding <=> %s) AS similarity
        FROM documents
        ORDER BY embedding <=> %s
        LIMIT %s;
        """,
        (query_vector, query_vector, INITIAL_K)
    )

    return cursor.fetchall()


# =====================================================
# 3. KEYWORD SEARCH
# =====================================================

def keyword_search(cursor, query):

    cursor.execute(
        """
        SELECT
            id,
            content,
            ts_rank(
                search_vector,
                plainto_tsquery('english', %s)
            ) AS keyword_score
        FROM documents
        WHERE search_vector @@
              plainto_tsquery('english', %s)
        ORDER BY keyword_score DESC
        LIMIT %s;
        """,
      
        (query, query, INITIAL_K)
    )

    return cursor.fetchall()


# =====================================================
# 4. RECIPROCAL RANK FUSION
# =====================================================

def reciprocal_rank_fusion(semantic_results, keyword_results):

    fused_results = {}

    # Add semantic ranking contributions
    for rank, row in enumerate(semantic_results, start=1):

        doc_id, content, similarity = row

        if doc_id not in fused_results:
            fused_results[doc_id] = {
                "id": doc_id,
                "content": content,
                "rrf_score": 0.0,
                "semantic_rank": None,
                "keyword_rank": None
            }

        fused_results[doc_id]["rrf_score"] += (
            1 / (RRF_K + rank)
        )

        fused_results[doc_id]["semantic_rank"] = rank

    # Add keyword ranking contributions
    for rank, row in enumerate(keyword_results, start=1):

        doc_id, content, keyword_score = row

        if doc_id not in fused_results:
            fused_results[doc_id] = {
                "id": doc_id,
                "content": content,
                "rrf_score": 0.0,
                "semantic_rank": None,
                "keyword_rank": None
            }

        fused_results[doc_id]["rrf_score"] += (
            1 / (RRF_K + rank)
        )

        fused_results[doc_id]["keyword_rank"] = rank

    # Sort by combined RRF score
    final_results = sorted(
        fused_results.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    return final_results[:INITIAL_K]

def retrieve(query,cursor):
    # generate query embedding
    query_vector=Vector(
        client.embed([
            "search_query: "+query
        ])[0]
    )
    # semantic retrieval
    semantic_results=semantic_search(
        cursor,
        query_vector
    )
    # keyword retrieval
    keyword_results=keyword_search(
        cursor,
        query
    )
    # rrf fusion
    hybrid_results=reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )
    # cross encoder reranking
    if hybrid_results:
        reranked_results=reranker.rerank(query,hybrid_results)[:FINAL_TOP_K]
    else:
        reranked_results=[]
    return reranked_results

# =====================================================
# 5. MAIN EXECUTION
# =====================================================

def main():

    query = "How can I regain access to my account?"

    password = getpass.getpass("PostgreSQL password: ")

    with psycopg.connect(
        host="localhost",
        port=5432,
        dbname="postgres",
        user="postgres",
        password=password
    ) as conn:

        register_vector(conn)

        with conn.cursor() as cursor:

            # Generate query embedding once
            query_vector = Vector(
                client.embed([
                    "search_query: " + query
                ])[0]
            )

            # Run both retrieval methods
            semantic_results = semantic_search(
                cursor, query_vector
            )

            keyword_results = keyword_search(
                cursor, query
            )

            # Combine rankings
            hybrid_results = reciprocal_rank_fusion(
                semantic_results,
                keyword_results
            )
    
    # =================================================
    # 6.RERANK AND  DISPLAY RESULTS
    # =================================================
    if hybrid_results:
        reranked_results=reranker.rerank(query,hybrid_results)[:FINAL_TOP_K]
    else:
        reranked_results=[]

    print("\nUSER QUERY:", query)

    print("\nSEMANTIC RESULTS:")
    for rank, row in enumerate(semantic_results, start=1):
        print(f"Rank {rank}: Document {row[0]}")

    print("\nKEYWORD RESULTS:")
    for rank, row in enumerate(keyword_results, start=1):
        print(f"Rank {rank}: Document {row[0]}")

    print("\nFINAL RERANKED RESULTS:")

    for rank, result in enumerate(reranked_results, start=1):

        print(f"\nRank: {rank}")
        print(f"Document ID: {result['id']}")
        print(f"Rerank Score: {result['rerank_score']:.4f}")
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print(f"Semantic Rank: {result['semantic_rank']}")
        print(f"Keyword Rank: {result['keyword_rank']}")
        print(f"Content: {result['content']}")


if __name__ == "__main__":
    main()
