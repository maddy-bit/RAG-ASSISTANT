
import asyncio
import time


# --------------------------------
# SYNCHRONOUS EXECUTION
# --------------------------------

def sync_task(name):
    print(f"Starting {name}")
    time.sleep(2)
    print(f"Finished {name}")


def run_sync():

    start = time.perf_counter()

    sync_task("A")
    sync_task("B")
    sync_task("C")

    elapsed = time.perf_counter() - start

    print(f"\nSync execution: {elapsed:.2f} seconds")


# --------------------------------
# ASYNCHRONOUS EXECUTION
# --------------------------------

async def async_task(name):

    print(f"Starting {name}")

    # await asyncio.sleep(2)
    time.sleep(2)

    print(f"Finished {name}")


async def run_async():

    start = time.perf_counter()

    await asyncio.gather(
        async_task("A"),
        async_task("B"),
        async_task("C")
    )

    elapsed = time.perf_counter() - start

    print(f"\nAsync execution: {elapsed:.2f} seconds")


# --------------------------------
# MAIN
# --------------------------------

if __name__ == "__main__":

    print("\nSYNCHRONOUS EXECUTION")

    run_sync()

    print("\nASYNCHRONOUS EXECUTION")

    asyncio.run(run_async())
