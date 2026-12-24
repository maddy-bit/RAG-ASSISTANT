import json
import urllib.error
import urllib.request


class EmbeddingClient:

    def __init__(self, model="nomic-embed-text:latest", timeout=120):
        self.model = model
        self.timeout = timeout
        self.api_url = "http://localhost:11434/api/embed"

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            raise ValueError("Input text cannot be empty.")

        payload = {
            "model": self.model,
            "input": texts,  # Fixed: changed from "inout" to "input"
        }

        request = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout
            ) as response:
                result = json.loads(response.read().decode("utf-8"))

            embeddings = result["embeddings"]
            if len(embeddings) != len(texts):
                raise RuntimeError(
                    "Number of returned embeddings does not match inputs."
                )
            return embeddings

        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Embedding API error: {error.code}: {details}"
            ) from error
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Cannot connect to OLLAMA: {error.reason}"
            ) from error
