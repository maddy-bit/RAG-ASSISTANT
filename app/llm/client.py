
import time
import httpx
from app.utils.http_retry import retry_http_request
from app.utils.service_errors import (UpstreamServiceUnavailable,UpstreamServiceTimeout)
API_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:3b-instruct"


class LLMClient:

    def __init__(
        self,
        client: httpx.AsyncClient,
        model=MODEL,
        temperature=0.1,
        timeout=120,
        max_output_tokens=150
    ):
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_output_tokens = max_output_tokens
        self.api_url = API_URL
        self.client = client

    async def chat(self, messages):

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_output_tokens
            }
        }

        start_time = time.perf_counter()

        try:
            response = await retry_http_request(
                lambda: self.client.post(
                    self.api_url,json=payload,timeout=self.timeout
                ),
                retryable_status_codes={429},max_attempts=3,base_delay=1,max_delay=8
            )

            # response.raise_for_status()
            data = response.json()

            latency = time.perf_counter() - start_time

            message = data.get("message", {})

            return {
                "content": message.get("content", "").strip(),
                "thinking": message.get("thinking", "").strip(),
                "latency": latency,
                "input_tokens": data.get("prompt_eval_count", 0),
                "output_tokens": data.get("eval_count", 0),
                "done_reason": data.get("done_reason")
            }

        except httpx.HTTPStatusError as error:
            raise RuntimeError(
                f"Ollama HTTP Error {error.response.status_code}: "
                f"{error.response.text}"
            ) from error

        except httpx.TimeoutException as error:
            raise UpstreamServiceTimeout(
                "Ollama request timed out."
            ) from error

        except httpx.RequestError as error:
            raise UpstreamServiceUnavailable(
                f" Ollama Connection failed: {error}"
            ) from error
