import asyncio

from app.utils.retry import retry_async


attempt_count = 0


async def unstable_operation():

    global attempt_count

    attempt_count += 1

    print(f"Attempt: {attempt_count}")

    if attempt_count < 3:
        raise ConnectionError("Temporary service failure")

    return "Operation successful"

async def permanently_failing_operation():
    print("Operation failed")
    raise ConnectionError("Service is unavailable")


async def test_permanent_failure():

    try:
        await retry_async(
            permanently_failing_operation,
            max_attempts=3,
            base_delay=0.2,
            max_delay=1
        )

    except ConnectionError as error:
        print("\nFinal failure:", error)


# Add inside main(), after the successful test:
async def main():

    result = await retry_async(
        unstable_operation,
        max_attempts=3,
        base_delay=1,
        max_delay=4
    )

    await test_permanent_failure()
    print("\nResult:", result)


if __name__ == "__main__":
    asyncio.run(main())