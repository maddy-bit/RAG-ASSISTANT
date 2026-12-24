import traceback
import os
import psycopg
from fastapi import FastAPI , HTTPException
from pydantic import BaseModel,Field
from pgvector.psycopg import register_vector

from app.rag.rag_pipeline import RAGPipeline

app=FastAPI(
    title="Agentic RAG Assistant",
    description="A RAG API using hybrid rretrieval and reranking",
    version="0.1.0"
)
class ASKRequest(BaseModel):
    question: str=Field(
        min_length=3,
        max_length=1000,
        deription="Question to ask the RAG Assistant"

    )
class AskResponse(BaseModel):
    question:str
    answer:str
    sources:list[int]
    latency:float
    input_tokens:int
    output_tokens:int
    done_reason:str |   None

def get_db_connection():
    password=os.getenv("PGPASSWORD")
    if not password:
        raise RuntimeError("PGPASSWORD environment variable is missing")
    conn=psycopg.connect(
        host="localhost",
        port=5432,
        dbname="postgres",
        user="postgres",
        password=password
    )
    register_vector(conn)
    return conn

@app.get("/")
def root():

    return {
        "message": "Agentic RAG Assistant API is running"
    }

@app.get("/health")
def health():
    return {
        "status":"healthy"
    }
@app.post("/ask",response_model=AskResponse)
def ask_question(request:ASKRequest):
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                rag=RAGPipeline(cursor)
                result=rag.generate_answer(request.question)
                print("\n========== DEBUG ==========")

                print("\nRETRIEVED DOCUMENTS:")
                for doc in result["documents"]:
                    print(f"ID: {doc['id']}")
                    print(f"CONTENT: {doc['content']}")

                print("\nCONTEXT SENT TO LLM:")
                print(result["context"])

                print("\nGENERATED ANSWER:")
                print(result["answer"])

                print("===========================\n")

        return AskResponse(
            question=request.question,
            answer=result["answer"],
            sources=[
                doc["id"] for doc in result["documents"]
            ],
            latency=result["latency"],
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            done_reason=result["done_reason"]

        )
    except psycopg.Error:
        raise HTTPException(
            status_code=503,
            detail="Database service is unavailable"
        )


    except Exception as e:
        print("\n========== RAG API ERROR ==========")
        traceback.print_exc()
        print("==================================\n")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )