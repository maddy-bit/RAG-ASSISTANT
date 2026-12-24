
import unittest
from unittest.mock import patch, MagicMock

from app.llm.client import LLMClient


class TestLLMClient(unittest.TestCase):

    def test_client_configuration(self):

        client = LLMClient(
            model="qwen3:4b",
            temperature=0.5,
            timeout=60
        )

        self.assertEqual(client.model, "qwen3:4b")
        self.assertEqual(client.temperature, 0.5)
        self.assertEqual(client.timeout, 60)

    @patch("app.llm.client.urllib.request.urlopen")
    def test_generate(self, mock_urlopen):

        mock_response = MagicMock()

        mock_response.read.return_value = (
            b'{"message":{"content":"Hello"},'
            b'"prompt_eval_count":10,'
            b'"eval_count":5}'
        )

        mock_urlopen.return_value.__enter__.return_value = mock_response

        client = LLMClient()

        response = client.generate("Hello")

        self.assertEqual(response["content"], "Hello")
        self.assertEqual(response["input_tokens"], 10)
        self.assertEqual(response["output_tokens"], 5)
        self.assertGreaterEqual(response["latency"], 0)


if __name__ == "__main__":
    unittest.main()
