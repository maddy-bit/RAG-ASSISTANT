import asyncio
import os
import time

from psycopg import AsyncConnection
from pgvector.psycopg import register_vector_async


async def test_database():
    password = os.getenv("PGPASSWORD")

    if not password:
        raise RuntimeError("PGPASSWORD environment variable is missing")

    start = time.perf_counter()

    async with await AsyncConnection.connect(
        host="localhost",
        port=5432,
        dbname="postgres",
        user="postgres",
        password=password
    ) as conn:

        await register_vector_async(conn)

        async with conn.cursor() as cur:
            await cur.execute("SELECT version();")
            result = await cur.fetchone()

            print("PostgreSQL version:")
            print(result[0])

            await cur.execute("SELECT COUNT(*) FROM documents;")
            count = await cur.fetchone()

            print(f"\nDocuments in database: {count[0]}")

    elapsed = time.perf_counter() - start
    print(f"\nTotal execution time: {elapsed:.3f}s")


if __name__ == "__main__":
    asyncio.run(test_database(),loop_factory=asyncio.SelectorEventLoop)