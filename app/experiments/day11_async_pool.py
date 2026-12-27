import asyncio
import os
import time

from psycopg_pool import AsyncConnectionPool
from pgvector.psycopg import register_vector_async


def configure_connection(conn):
    # This callback is synchronous, so don't use it
    # for async vector registration.
    pass


async def main():
    password = os.getenv("PGPASSWORD")

    if not password:
        raise RuntimeError("PGPASSWORD is missing")

    pool = AsyncConnectionPool(
        conninfo=(
            "host=localhost "
            "port=5432 "
            "dbname=postgres "
            "user=postgres"
        ),
        kwargs={"password": password},
        min_size=1,
        max_size=5,
        open=False,
    )

    start = time.perf_counter()

    await pool.open()
    await pool.wait()

    try:
        async def run_query(request_id):
            async with pool.connection() as conn:
                await register_vector_async(conn)

                async with conn.cursor() as cur:
                    await cur.execute("SELECT COUNT(*) FROM documents")
                    result = await cur.fetchone()

                    print(
                        f"Request {request_id}: "
                        f"{result[0]} documents"
                    )

        await asyncio.gather(
            run_query(1),
            run_query(2),
            run_query(3),
        )

    finally:
        await pool.close()

    print(
        f"\nTotal execution time: "
        f"{time.perf_counter() - start:.3f}s"
    )


if __name__ == "__main__":
    asyncio.run(
        main(),
        loop_factory=asyncio.SelectorEventLoop
    )