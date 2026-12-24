import math

def precision_at_k(retrieved_ids,relevant_ids,k):
    top_k=retrieved_ids[:k]

    if not top_k:
        return 0.0

    relevant_count=sum(
        1 for doc_id in top_k
        if doc_id in relevant_ids
    )
    return relevant_count/len(top_k)

def recall_at_k(retrieved_ids,relevant_ids,k):
    if not relevant_ids:
        return 0.0
    top_k=retrieved_ids[:k]
    relevant_count=sum(1 for doc_id in top_k
                       if doc_id in relevant_ids
                       )
    return relevant_count/len(relevant_ids)

def hit_at_k(retrieved_ids,relevant_ids,k):
    top_k=retrieved_ids[:k]
    return int(
        any(doc_id in relevant_ids for doc_id in top_k)
    )

def reciprocal_rank(retrieved_ids,relevant_ids):
    for rank ,doc_id in enumerate (retrieved_ids,start=1):
        if doc_id in relevant_ids:
            return 1/rank 
    return 0.0

def dcg_at_k(retrieved_ids,relevance_grades,k):
    score=0.0
    for rank ,doc_id in enumerate(retrieved_ids[:k],start=1):
        relevance=relevance_grades.get(doc_id,0)

        score+=(
            (2**relevance-1)/math.log2(rank+1)
        )
    return score

def ndcg_at_k(retrieved_ids,relevance_grades,k):
    actual_dcg=dcg_at_k(
        retrieved_ids,
        relevance_grades,k
    )
    ideal_ids=sorted(
        relevance_grades,
        key=lambda doc_id:relevance_grades[doc_id],
        reverse=True

    )
    ideal_dcg=dcg_at_k(
        ideal_ids,
        relevance_grades,
        k
    )
    if ideal_dcg==0:
        return 0.0
    return actual_dcg/ideal_dcg