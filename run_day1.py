
from app.llm.client import LLMClient


def main():

    # Create one reusable client
    client = LLMClient(
        model="qwen3:4b",
        temperature=0.2,
        timeout=120
    )

    prompts = [
        "What is an LLM?",
        "Explain transformer architecture.",
        "What are embeddings?",
        "Explain RAG with an example.",
        "What is the difference between AI and ML?"
    ]

    latencies = []

    print("Starting LLM evaluation...\n")

    for i, prompt in enumerate(prompts, start=1):

        print(f"\nRequest {i}")
        print("Prompt:", prompt)

        try:

            response = client.generate(prompt)

            latency = response["latency"]

            latencies.append(latency)

            print("\nResponse:", response["content"])

            print("Input tokens:", response["input_tokens"])

            print("Output tokens:", response["output_tokens"])

            print("Latency:", round(latency, 3), "seconds")

        except RuntimeError as error:

            print("Request failed:", error)

    # Calculate average latency
    if latencies:

        average_latency = sum(latencies) / len(latencies)

        print("\n----------------------------")
        print("EVALUATION SUMMARY")
        print("----------------------------")

        print("Successful requests:", len(latencies))

        print(
            "Average latency:",
            round(average_latency, 3),
            "seconds"
        )
        print("Done reason:", response["done_reason"])

        print("Response characters:", response["response_length"])

        print("Generation speed:", round(
            response["tokens_per_second"], 2
        ), "tokens/sec")

    else:
        print("No successful requests.")


if __name__ == "__main__":
    main()
