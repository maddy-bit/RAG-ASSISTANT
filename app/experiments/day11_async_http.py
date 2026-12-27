import asyncio
import time
import httpx

OLLAMA_URL = "http://localhost:11434/api/tags"


async def fetch_models(client, request_id):
    start = time.perf_counter()

    response = await client.get(OLLAMA_URL)
    response.raise_for_status()

    elapsed = time.perf_counter() - start

    print(f"Request {request_id}: {elapsed:.2f}s")

    return response.json()


async def main():
    start = time.perf_counter()

    async with httpx.AsyncClient(timeout=30) as client:
        results = await asyncio.gather(
            fetch_models(client, 1),
            fetch_models(client, 2),
            fetch_models(client, 3)
        )

    total_time = time.perf_counter() - start

    print(f"\nCompleted requests: {len(results)}")
    print(f"Total execution time: {total_time:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())