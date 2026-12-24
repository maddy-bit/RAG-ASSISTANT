import getpass
import psycopg
from pgvector.psycopg import register_vector
from app.retrieval.hybrid_search import retrieve

from app.evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    hit_at_k,
    reciprocal_rank,
    ndcg_at_k
)
evaluation_dataset = [
    {
        "query": "How can I regain access to my account?",
        "relevant_ids": {1, 4},
        "grades": {1: 2, 4: 3}
    },
    {
        "query": "PostgreSQL relational database",
        "relevant_ids": {2},
        "grades": {2: 3}
    },
    {
        "query": "How do I package an application into containers?",
        "relevant_ids": {5},
        "grades": {5: 3}
    }
]
def evaluate_retrieval(retrieval_function):
    all_metrics={
        "precision@3":[],
        "recall@3":[],
        "hit@3":[],
        "rr":[],
        "ndcg@3":[],
    }
    for item in evaluation_dataset:
        query=item["query"]
        relevant_ids=item["relevant_ids"]
        grades=item["grades"]
        retrieved_ids=retrieval_function(query)

        all_metrics["precision@3"].append(
            precision_at_k(retrieved_ids,relevant_ids,3)
        )
        all_metrics["recall@3"].append(
            recall_at_k(retrieved_ids, relevant_ids, 3)
        )

        all_metrics["hit@3"].append(
            hit_at_k(retrieved_ids, relevant_ids, 3)
        )

        all_metrics["rr"].append(
            reciprocal_rank(retrieved_ids, relevant_ids)
        )

        all_metrics["ndcg@3"].append(
            ndcg_at_k(retrieved_ids, grades, 3)
        )

    print("\nEVALUATION RESULTS")
    for metric ,values in all_metrics.items():
        average=sum(values)/len(values)

        print(f"{metric}:{average:.4f}")

def get_retrieved_ids(query,cursor):
    results=retrieve(query,cursor)
    return [
        document["id"] for document in results
    ]

def main():
    password = getpass.getpass("PostgreSQL password: ")

    with psycopg.connect(
        host="localhost",
        port=5432,
        dbname="postgres",
        user="postgres",
        password=password
    ) as conn:

        register_vector(conn)

        with conn.cursor() as cursor:
            evaluate_retrieval(
                lambda query: get_retrieved_ids(query, cursor)
            )


if __name__ == "__main__":
    main()