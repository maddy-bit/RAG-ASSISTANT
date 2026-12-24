
import getpass
import psycopg
from pgvector.psycopg import register_vector

from app.rag.rag_pipeline import RAGPipeline


def main():

    password = getpass.getpass("Enter PostgreSQL password: ")

    queries = [
        "How can I regain access to my account?",
        "What is PostgreSQL?",
        "How do I package an application into containers?",
        "Which command is used to build a Docker image?"
    ]

    try:
        with psycopg.connect(
            host="localhost",
            port=5432,
            dbname="postgres",
            user="postgres",
            password=password
        ) as conn:

            register_vector(conn)

            with conn.cursor() as cursor:

                rag = RAGPipeline(cursor)

                for query in queries:

                    print("\n" + "=" * 60)
                    print("QUESTION:", query)

                    result = rag.generate_answer(query)

                    print("\nRETRIEVED DOCUMENTS:")

                    for doc in result["documents"]:
                        print(
                            f"Document {doc['id']}: "
                            f"{doc['content']}"
                        )

                    print("\nGENERATED ANSWER:")
                    print(result["answer"])

                    print("\nTHINKING FIELD:")
                    print(result["thinking"] or "Empty")

                    print("\nLATENCY:", round(result["latency"], 2))
                    print("INPUT TOKENS:", result["input_tokens"])
                    print("OUTPUT TOKENS:", result["output_tokens"])
                    print("DONE REASON:", result["done_reason"])

    except psycopg.Error as e:
        print("Database connection error:", e)


if __name__ == "__main__":
    main()
