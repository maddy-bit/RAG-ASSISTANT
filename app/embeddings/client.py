
import httpx


class EmbeddingClient:

    def __init__(
        self,
        client: httpx.AsyncClient,
        model="nomic-embed-text:latest"
    ):
        self.model = model
        self.api_url = "http://localhost:11434/api/embed"
        self.client = client

    async def embed(self, texts):

        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            raise ValueError("Input text cannot be empty.")

        payload = {
            "model": self.model,
            "input": texts
        }

        try:
            response = await self.client.post(
                self.api_url,
                json=payload
            )

            response.raise_for_status()
            result = response.json()

            embeddings = result["embeddings"]

            if len(embeddings) != len(texts):
                raise RuntimeError(
                    "Number of returned embeddings does not match inputs."
                )

            return embeddings

        except httpx.HTTPStatusError as error:
            raise RuntimeError(
                f"Embedding API error: {error.response.status_code}: "
                f"{error.response.text}"
            ) from error

        except httpx.RequestError as error:
            raise RuntimeError(
                f"Cannot connect to Ollama: {error}"
            ) from error
