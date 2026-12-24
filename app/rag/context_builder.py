def build_context(documents):

    if not documents:
        return "No relevant documents were found."

    context_parts = []

    for doc in documents:

        document_text = (
            f"[Document {doc['id']}]\n"
            f"{doc['content']}"
        )

        context_parts.append(document_text)

    return "\n\n".join(context_parts)