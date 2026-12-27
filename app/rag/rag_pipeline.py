
from app.retrieval.hybrid_search import HybridSearch
from app.rag.context_builder import build_context
from app.rag.prompt_builder import build_prompt
from app.llm.client import LLMClient


class RAGPipeline:

    def __init__(self, embedding_client, reranker, http_client):

        self.hybrid_search = HybridSearch(
            embedding_client=embedding_client,
            reranker=reranker
        )

        self.llm = LLMClient(http_client)

    async def generate_answer(self, query, cursor):

        # 1. Retrieve relevant documents
        documents = await self.hybrid_search.retrieve(
            query,
            cursor
        )

        # 2. Build context
        context = build_context(documents)

        # 3. Build prompt
        messages = build_prompt(query, context)

        # 4. Generate answer
        response = await self.llm.chat(messages)

        return {
            "query": query,
            "documents": documents,
            "context": context,
            "answer": response["content"],
            "thinking": response["thinking"],
            "latency": response["latency"],
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "done_reason": response["done_reason"]
        }
