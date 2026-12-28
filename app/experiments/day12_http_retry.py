
import asyncio
import httpx

from app.utils.http_retry import retry_http_request


attempt_count = 0


async def unstable_request():

    global attempt_count
    attempt_count += 1

    print(f"Attempt: {attempt_count}")

    if attempt_count < 3:
        return httpx.Response(
            status_code=503,
            request=httpx.Request("GET", "http://test.local")
        )

    return httpx.Response(
        status_code=200,
        json={"status": "success"},
        request=httpx.Request("GET", "http://test.local")
    )


async def main():

    result = await retry_http_request(
        unstable_request,
        max_attempts=3,
        base_delay=0.2,
        max_delay=1
    )

    print("\nFinal status:", result.status_code)
    print("Response:", result.json())


if __name__ == "__main__":
    asyncio.run(main())
