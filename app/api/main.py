
import os
import time
import logging
import asyncio
from app.utils.service_errors import (UpstreamServiceUnavailable,UpstreamServiceTimeout)
from contextlib import asynccontextmanager
from app.middleware.request_id import RequestIDMiddleware
import httpx
import psycopg

from psycopg_pool import AsyncConnectionPool
from pgvector.psycopg import register_vector_async

from fastapi import FastAPI, HTTPException, Depends, Request
from pydantic import BaseModel, Field

from app.embeddings.client import EmbeddingClient
from app.retrieval.reranker import Reranker
from app.rag.rag_pipeline import RAGPipeline


# LOGGING

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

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
    cursor=Depends(get_db_cursor)
):

    start_time = time.perf_counter()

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

        total_latency = time.perf_counter() - start_time

        logger.info(
            "RAG request completed | total_latency=%.3f | "
            "generation_latency=%.3f | output_tokens=%s",
            total_latency,
            result["latency"],
            result["output_tokens"]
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
