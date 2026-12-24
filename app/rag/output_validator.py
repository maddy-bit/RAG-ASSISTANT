def is_valid_answer(answer):
    if not answer or not answer.strip():
        return False

    answer_lower = answer.lower()

    reasoning_patterns = [
    "let me think",
    "let me check",
    "let me tackle",
    "looking at the documents",
    "looking at document",
    "the user wants",
    "the question is",
    "the rules say",
    "i need to make sure",
    "the answer should be",
    "wait,",
    "</think>",
    "<think>"
    ]

    for pattern in reasoning_patterns:
        if pattern in answer_lower:
            return False

    return True