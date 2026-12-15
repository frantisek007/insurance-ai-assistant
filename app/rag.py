import time
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.embeddings import embed_query
from app.llm_client import generate_grounded_answer
from app.models import PolicyChunk
from app.schemas import LatencyMetrics, QueryResponse, SourcePassage


REFUSAL_PREFIX = "REFUSAL:"


def retrieve_relevant_chunks(
    db: Session,
    question: str,
    top_k: int,
    max_distance: float,
) -> tuple[list[tuple[PolicyChunk, float]], float]:
    t0 = time.perf_counter()
    query_vector = embed_query(question)

    distance_expr = PolicyChunk.embedding.cosine_distance(query_vector).label("cosine_distance")
    stmt = (
        select(PolicyChunk, distance_expr)
        .where(distance_expr <= max_distance)
        .order_by(distance_expr.asc())
        .limit(top_k)
    )
    rows = db.execute(stmt).all()
    retrieval_ms = (time.perf_counter() - t0) * 1000.0
    return [(row[0], float(row[1])) for row in rows], retrieval_ms


def run_rag_query(
    db: Session,
    question: str,
    top_k: int | None = None,
    max_distance: float | None = None,
    model: str | None = None,
) -> QueryResponse:
    effective_top_k = top_k if top_k is not None else settings.top_k_chunks
    effective_max_dist = max_distance if max_distance is not None else settings.max_cosine_distance
    effective_model = model or settings.anthropic_model

    matched_rows, retrieval_ms = retrieve_relevant_chunks(
        db=db,
        question=question,
        top_k=effective_top_k,
        max_distance=effective_max_dist,
    )

    sources: list[SourcePassage] = []
    context_blocks: list[str] = []

    for chunk, distance in matched_rows:
        similarity = round(max(0.0, 1.0 - distance), 4)
        clean_dist = round(distance, 4)
        sources.append(
            SourcePassage(
                chunk_id=chunk.id,
                document_name=chunk.document_name,
                section_title=chunk.section_title,
                chunk_index=chunk.chunk_index,
                cosine_distance=clean_dist,
                similarity_score=similarity,
                excerpt=chunk.content,
            )
        )
        context_blocks.append(
            f"[Document: {chunk.document_name} | Section: {chunk.section_title} | Chunk #{chunk.chunk_index}]\n"
            f"{chunk.content}"
        )

    if not sources:
        total_ms = round(retrieval_ms, 2)
        refusal_text = (
            "I cannot answer this question because no sufficiently relevant passages were found "
            "in the available insurance policy documents."
        )
        return QueryResponse(
            question=question,
            answered=False,
            refusal_reason="No chunks within similarity threshold.",
            answer=refusal_text,
            model=effective_model,
            sources=[],
            latency=LatencyMetrics(
                retrieval_ms=round(retrieval_ms, 2),
                generation_ms=0.0,
                total_ms=total_ms,
            ),
        )

    gen_t0 = time.perf_counter()
    raw_answer = generate_grounded_answer(
        question=question,
        context_blocks=context_blocks,
        model=effective_model,
    )
    generation_ms = (time.perf_counter() - gen_t0) * 1000.0
    total_ms = retrieval_ms + generation_ms

    if raw_answer.upper().startswith(REFUSAL_PREFIX):
        cleaned_refusal = raw_answer[len(REFUSAL_PREFIX) :].strip() or (
            "The provided insurance policy excerpts do not contain enough information to answer this question."
        )
        return QueryResponse(
            question=question,
            answered=False,
            refusal_reason="Model declined to answer based on insufficient context in policy documents.",
            answer=cleaned_refusal,
            model=effective_model,
            sources=sources,
            latency=LatencyMetrics(
                retrieval_ms=round(retrieval_ms, 2),
                generation_ms=round(generation_ms, 2),
                total_ms=round(total_ms, 2),
            ),
        )

    return QueryResponse(
        question=question,
        answered=True,
        refusal_reason=None,
        answer=raw_answer,
        model=effective_model,
        sources=sources,
        latency=LatencyMetrics(
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            total_ms=round(total_ms, 2),
        ),
    )
