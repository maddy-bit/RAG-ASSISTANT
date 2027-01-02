from prometheus_client import Counter, Histogram, Gauge

# Total API requests
REQUEST_COUNT = Counter(
    "rag_requests_total",
    "Total number of RAG API requests",
    ["method", "endpoint", "status"]
)

# Request duration
REQUEST_LATENCY = Histogram(
    "rag_request_duration_seconds",
    "RAG API request duration in seconds",
    ["endpoint"]
)

# Currently active requests
ACTIVE_REQUESTS = Gauge(
    "rag_active_requests",
    "Number of currently active RAG requests"
)

# LLM generation duration
LLM_LATENCY = Histogram(
    "rag_llm_duration_seconds",
    "LLM generation duration in seconds"
)