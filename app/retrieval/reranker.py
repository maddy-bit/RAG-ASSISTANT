
import asyncio
from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(self, max_concurrent_inferences=1):

        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        self.inference_semaphore = asyncio.Semaphore(
            max_concurrent_inferences
        )

    async def rerank(self, query, documents):

        pairs = [
            (query, doc["content"])
            for doc in documents
        ]

        async with self.inference_semaphore:

            scores = await asyncio.to_thread(
                self.model.predict,
                pairs
            )

        results = []

        for doc, score in zip(documents, scores):
            results.append({
                **doc,
                "rerank_score": float(score)
            })

        results.sort(
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return results
