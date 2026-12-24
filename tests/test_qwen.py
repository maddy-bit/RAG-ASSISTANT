import requests
import json

url = "http://localhost:11434/api/chat"

payload = {
    "model": "qwen3:4b",
    "messages": [
        {
            "role": "user",
            "content": "Define an LLM in two sentences."
        }
    ],
    "stream": False,
    "think": False,
    "options": {
        "temperature": 0.2,
        "num_predict": 300
    }
}

response = requests.post(url, json=payload, timeout=120)

print("Status:", response.status_code)

data = response.json()

print(json.dumps(data, indent=2))
print(data.get("done_reason"))
print(data.get("message", {}).get("thinking"))
print(data.get("message", {}).get("content"))