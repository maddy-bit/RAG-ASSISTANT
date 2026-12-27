
from pgvector import Vector

from app.embeddings.client import EmbeddingClient
from app.retrieval.reranker import Reranker


INITIAL_K = 10
FINAL_TOP_K = 3
RRF_K = 60


class HybridSearch:

    def __init__(self, embedding_client, reranker):
        self.client = embedding_client
        self.reranker = reranker

    async def semantic_search(self, cursor, query_vector):

        await cursor.execute(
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

        return await cursor.fetchall()

    async def keyword_search(self, cursor, query):

        await cursor.execute(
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

        return await cursor.fetchall()

    def reciprocal_rank_fusion(
        self,
        semantic_results,
        keyword_results
    ):

        fused_results = {}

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

        final_results = sorted(
            fused_results.values(),
            key=lambda x: x["rrf_score"],
            reverse=True
        )

        return final_results[:INITIAL_K]

    async def retrieve(self, query, cursor):

        vectors = await self.client.embed(
            ["search_query: " + query]
        )

        query_vector = Vector(vectors[0])

        semantic_results = await self.semantic_search(
            cursor,
            query_vector
        )

        keyword_results = await self.keyword_search(
            cursor,
            query
        )

        hybrid_results = self.reciprocal_rank_fusion(
            semantic_results,
            keyword_results
        )

        if hybrid_results:
            reranked_results = await self.reranker.rerank(
                query,
                hybrid_results
            )
            return reranked_results[:FINAL_TOP_K]

        return []
