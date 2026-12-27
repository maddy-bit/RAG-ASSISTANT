
import asyncio
import time
import httpx


API_URL = "http://127.0.0.1:8000/ask"


async def ask(client, question, request_id):

    start = time.perf_counter()

    response = await client.post(
        API_URL,
        json={"question": question}
    )

    response.raise_for_status()

    result = response.json()

    elapsed = time.perf_counter() - start

    print(f"\nRequest {request_id}")
    print("Question:", question)
    print("Answer:", result["answer"])
    print("Total API latency:", result["total_latency"])
    print("Client latency:", round(elapsed, 3))

    return result


async def main():

    questions = [
        "What is PostgreSQL?",
        "What is Docker?"
    ]

    start = time.perf_counter()

    async with httpx.AsyncClient(timeout=180) as client:

        results = await asyncio.gather(
            *[
                ask(client, question, index + 1)
                for index, question in enumerate(questions)
            ]
        )

    total = time.perf_counter() - start

    print("\n-------------------------")
    print("Concurrent requests:", len(results))
    print("Total elapsed time:", round(total, 3), "seconds")


if __name__ == "__main__":
    asyncio.run(main())
