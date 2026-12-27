
import asyncio
import httpx

from app.embeddings.client import EmbeddingClient
from app.llm.client import LLMClient


async def main():

    async with httpx.AsyncClient(timeout=120) as client:

        embedding = EmbeddingClient(client)
        llm = LLMClient(client)

        # Test embedding
        vectors = await embedding.embed([
            "search_query: What is PostgreSQL?"
        ])

        print("Embedding dimension:", len(vectors[0]))

        # Test LLM
        messages = [
            {
                "role": "user",
                "content": "Explain PostgreSQL in one sentence."
            }
        ]

        result = await llm.chat(messages)

        print("\nLLM answer:", result["content"])
        print("Input tokens:", result["input_tokens"])
        print("Output tokens:", result["output_tokens"])
        print("Latency:", round(result["latency"], 3))


if __name__ == "__main__":
    asyncio.run(main())
