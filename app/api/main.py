from fastapi import Request
import os
import time
import logging
import asyncio
from app.utils.service_errors import (UpstreamServiceUnavailable,UpstreamServiceTimeout)
from contextlib import asynccontextmanager
from app.middleware.request_id import RequestIDMiddleware
import httpx
import psycopg
from app.utils.json_logging import JSONFormatter
from psycopg_pool import AsyncConnectionPool
from pgvector.psycopg import register_vector_async

from fastapi import FastAPI, HTTPException, Depends, Request
from pydantic import BaseModel, Field

from app.embeddings.client import EmbeddingClient
from app.retrieval.reranker import Reranker
from app.rag.rag_pipeline import RAGPipeline
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
from app.utils.metrics import (
    REQUEST_COUNT,
    REQUEST_LATENCY,
    ACTIVE_REQUESTS,
    LLM_LATENCY
)
# LOGGING

logging.basicConfig(
    level=logging.INFO,
    handlers=[logging.StreamHandler()]
)

for handler in logging.getLogger().handlers:
    handler.setFormatter(JSONFormatter())

logger = logging.getLogger(__name__)


# DATABASE CONFIGURATION

async def configure_connection(conn):
    await register_vector_async(conn)


def create_pool():

    password = os.getenv("PGPASSWORD")

    if not password:
        raise RuntimeError(
            "PGPASSWORD environment variable is missing"
        )

    return AsyncConnectionPool(
        conninfo=(
            "host=localhost "
            "port=5432 "
            "dbname=postgres "
            "user=postgres"
        ),
        kwargs={
            "password": password
        },
        min_size=1,
        max_size=5,
        configure=configure_connection,
        open=False
    )


# APPLICATION LIFECYCLE

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting RAG API")

    pool = create_pool()

    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(120.0)
    )

    try:

        await pool.open()
        await pool.wait()

        logger.info("Async database pool started")

        app.state.db_pool = pool
        app.state.http_client = http_client

        app.state.embedding_client = EmbeddingClient(
            http_client
        )

        app.state.reranker = Reranker()

        logger.info("Reranker initialized")

        yield

    finally:

        await pool.close()
        await http_client.aclose()

        logger.info("Async database pool closed")
        logger.info("HTTP client closed")


app = FastAPI(
    title="Agentic RAG Assistant",
    description="Production oriented RAG API",
    version="03.0",
    lifespan=lifespan
)

app.add_middleware(RequestIDMiddleware)
# REQUEST / RESPONSE MODELS

class AskRequest(BaseModel):

    question: str = Field(
        min_length=3,
        max_length=1000
    )


class AskResponse(BaseModel):

    question: str
    answer: str
    sources: list[int]
    latency: float
    total_latency: float
    input_tokens: int
    output_tokens: int
    done_reason: str | None


# ASYNC DATABASE DEPENDENCY

async def get_db_cursor(request: Request):

    pool = request.app.state.db_pool

    async with pool.connection() as conn:

        async with conn.cursor() as cursor:

            yield cursor


# ROUTES

@app.get("/")
async def root():

    return {
        "message": "Agentic RAG Assistant API is running"
    }


@app.get("/health")
async def health():

    return {
        "status": "healthy"
    }


@app.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    http_request: Request,
    cursor=Depends(get_db_cursor)
):

    start_time = time.perf_counter()
    ACTIVE_REQUESTS.inc()
    try:

        rag = RAGPipeline(
            embedding_client=app.state.embedding_client,
            reranker=app.state.reranker,
            http_client=app.state.http_client
        )

        result = await rag.generate_answer(
            request.question,
            cursor
        )
        LLM_LATENCY.observe(result["latency"])
        total_latency = time.perf_counter() - start_time

        logger.info(
            
            "rag_request_completed",
            extra={
            "request_id": http_request.state.request_id,
            "total_latency": round(total_latency, 4),
            "generation_latency": round(result["latency"], 4),
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "source_count": len(result["documents"]),
            "status_code": 200
            }
        )
        
        return AskResponse(
            question=request.question,
            answer=result["answer"],
            sources=[
                doc["id"] for doc in result["documents"]
            ],
            latency=result["latency"],
            total_latency=round(total_latency, 4),
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            done_reason=result["done_reason"]
        )

    except psycopg.Error:

        logger.exception("PostgreSQL operation failed")

        raise HTTPException(
            status_code=503,
            detail="Database service is unavailable"
        )
    except UpstreamServiceTimeout:
        logger.exception("Upstream service timed out")

        raise HTTPException(
        status_code=504,
        detail="AI service request timed out"
        )

    except UpstreamServiceUnavailable:
        logger.exception("Upstream service unavailable")
        raise HTTPException(status_code=503,detail="AI service is temporarily unavailable")
    except Exception:

        logger.exception("RAG generation failed")

        raise HTTPException(
            status_code=500,
            detail="RAG generation failed"
        )
    finally:
        total_latency = time.perf_counter() - start_time

        REQUEST_LATENCY.labels(
            endpoint="/ask"
        ).observe(total_latency)

        ACTIVE_REQUESTS.dec()

@app.get("/metrics")
async def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )