
import httpx
from app.utils.http_retry import retry_http_request
from app.utils.service_errors import (UpstreamServiceUnavailable,UpstreamServiceTimeout)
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
            response = await retry_http_request(
                lambda:self.client.post(self.api_url,json=payload
            ),
            retryable_status_codes={429, 502, 503, 504},max_attempts=3,base_delay=1,max_delay=8
            )

            # response.raise_for_status()
            result = response.json()

            embeddings = result["embeddings"]

            if len(embeddings) != len(texts):
                raise RuntimeError(
                    "Number of returned embeddings does not match inputs."
                )

            return embeddings
        except httpx.TimeoutException as error:
            raise UpstreamServiceTimeout(
                "Ollama embedding request timed out."
            ) from error
        except httpx.HTTPStatusError as error:
            raise RuntimeError(
                f"Embedding API error: {error.response.status_code}: "
                f"{error.response.text}"
            ) from error

        except httpx.RequestError as error:
            raise UpstreamServiceUnavailable(
                f" Ollama  Connection failed: {error}"
            ) from error
