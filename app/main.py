from contextlib import asynccontextmanager
import httpx
from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db, init_db
from app.models import PolicyChunk
from app.rag import run_rag_query
from app.schemas import HealthResponse, QueryRequest, QueryResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Hybrid Retrieval-Augmented Generation (RAG) API for insurance policy documents.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    db_status = "ok"
    chunk_count = 0
    try:
        db.execute(text("SELECT 1"))
        chunk_count = db.execute(select(func.count(PolicyChunk.id))).scalar_one()
    except Exception as exc:
        db_status = f"error: {exc}"

    llm_status = "configured" if bool(settings.anthropic_api_key) else "missing_api_key"
    overall_status = "ok" if db_status == "ok" and llm_status == "configured" else "degraded"

    return HealthResponse(
        status=overall_status,
        database=db_status,
        llm_provider=llm_status,
        embedding_model=settings.embedding_model,
        chunk_count=chunk_count,
    )


@app.post("/query", response_model=QueryResponse)
def query_policy(payload: QueryRequest, db: Session = Depends(get_db)) -> QueryResponse:
    try:
        return run_rag_query(
            db=db,
            question=payload.question,
            top_k=payload.top_k,
            max_distance=payload.max_distance,
            model=payload.model,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Anthropic Claude API error: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Internal RAG processing error: {exc}",
        ) from exc
