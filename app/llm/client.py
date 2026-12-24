import json
import time
import socket
import urllib.request
import urllib.error


API_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:3b-instruct"


class LLMClient:

    def __init__(
        self,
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

    def chat(self, messages):

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_output_tokens
            }
        }

        request_data = json.dumps(payload).encode("utf-8")

        request = urllib.request.Request(
            self.api_url,
            data=request_data,
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        start_time = time.perf_counter()

        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout
            ) as response:

                data = json.loads(response.read().decode("utf-8"))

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

        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Ollama HTTP Error {e.code}: {error_body}"
            )

        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Cannot connect to Ollama: {e.reason}"
            )

        except socket.timeout:
            raise RuntimeError("Ollama request timed out.")