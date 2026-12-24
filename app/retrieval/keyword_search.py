
import psycopg


class KeywordSearch:

    def __init__(self, connection_string):
        self.connection_string = connection_string

    def search(self, query, limit=3):

        with psycopg.connect(self.connection_string) as conn:

            with conn.cursor() as cursor:

                cursor.execute(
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
                    (query, query, limit)
                )

                results = cursor.fetchall()

        return [
            {
                "id": row[0],
                "content": row[1],
                "score": float(row[2])
            }
            for row in results
        ]


if __name__ == "__main__":

    import getpass

    password = getpass.getpass("PostgreSQL password: ")

    connection_string = (
        f"host=localhost "
        f"port=5432 "
        f"dbname=postgres "
        f"user=postgres "
        f"password={password}"
    )

    search_engine = KeywordSearch(connection_string)

    query = "PostgreSQL database"

    results = search_engine.search(query)

    print("\nKEYWORD SEARCH RESULTS")

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Document ID: {result['id']}")
        print(f"Score: {result['score']:.6f}")
        print(f"Content: {result['content']}")
