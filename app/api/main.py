
import os
import time
from contextlib import asynccontextmanager
import logging


import psycopg
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector
from fastapi import (FastAPI , HTTPException,Depends,Request)
from pydantic import BaseModel,Field

from app.rag.rag_pipeline import RAGPipeline

# LOGGING
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger=logging.getLogger(__name__)

# DATABASE CONFIGURARION
def configure_connection(conn):
    register_vector(conn)

def create_pool():
    password=os.getenv("PGPASSWORD")
    if not password:
        raise RuntimeError("PGPASSWORD environment variable is missing")
    return ConnectionPool(
        conninfo="",
        kwargs={
            "host":"localhost",
            "port":5432,
            "dbname":"postgres",
            "user":"postgres",
            "password":password
        },
        min_size=1,
        max_size=5,
        configure=configure_connection,
        open=False
    )

# APPLICATION LIFECYCLE

@asynccontextmanager
async def lifespan(app:FastAPI):
    logger.info("Starting RAG API")
    pool=create_pool()
    pool.open(wait=True)

    app.state.db_pool=pool
    logger.info("Database connection pool started")
    yield
    pool.close()
    logger.info("Database connection pool closed")

app=FastAPI(
    title="Agentic RAG Assistant",
    description="Production oriented RAG API",
    version="02.0",
    lifespan=lifespan
)


# ---------------------------------------
# REQUEST / RESPONSE MODELS
# ---------------------------------------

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

# DATABASE DEPENDECY
def get_db_cursor(request:Request):
    pool=request.app.state.db_pool
    with pool.connection() as conn:
        with conn.cursor() as cursor:
            yield cursor

# ---------------------------------------
# ROUTES
# ---------------------------------------

@app.get("/")
def root():

    return {
        "message": "Agentic RAG Assistant API is running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


@app.post("/ask", response_model=AskResponse)
def ask_question(
    request: AskRequest,
    cursor=Depends(get_db_cursor)
):

    start_time = time.perf_counter()

    try:

        rag = RAGPipeline(cursor)

        result = rag.generate_answer(request.question)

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

    except Exception:

        logger.exception("RAG generation failed")

        raise HTTPException(
            status_code=500,
            detail="RAG generation failed"
        )