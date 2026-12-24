def build_prompt(query, context):

    system_prompt = """
You are a concise retrieval-augmented question-answering assistant.

Follow these rules strictly:

1. Answer only using the supplied context.
2. Return only the final answer.
3. Never include analysis, reasoning, or thinking.
4. Cite every factual answer using [Document ID].
5. If the context does not contain the answer, return exactly:
   I don't have enough information in the provided documents.
6. Keep the answer within two sentences.
"""

    user_prompt = f"""
CONTEXT:
{context}

QUESTION:
{query}

Provide the final answer only.
"""

    return [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]