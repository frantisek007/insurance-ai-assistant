import argparse
from pathlib import Path
import re
from sqlalchemy.dialects.postgresql import insert

from app.config import settings
from app.database import SessionLocal, init_db
from app.embeddings import embed_texts
from app.models import PolicyChunk


def parse_markdown_into_chunks(
    text: str,
    document_name: str,
    max_chars: int = 700,
    overlap_chars: int = 100,
) -> list[dict]:
    lines = text.splitlines()
    current_section = "General"
    section_buffer: list[str] = []
    sections: list[tuple[str, str]] = []

    for line in lines:
        heading_match = re.match(r"^#{1,3}\s+(.+)$", line.strip())
        if heading_match:
            if section_buffer:
                sections.append((current_section, "\n".join(section_buffer).strip()))
                section_buffer = []
            current_section = heading_match.group(1).strip()
        else:
            section_buffer.append(line)

    if section_buffer:
        sections.append((current_section, "\n".join(section_buffer).strip()))

    chunks: list[dict] = []
    chunk_idx = 0

    for sec_title, sec_body in sections:
        if not sec_body:
            continue
        if len(sec_body) <= max_chars:
            chunks.append(
                {
                    "document_name": document_name,
                    "section_title": sec_title,
                    "chunk_index": chunk_idx,
                    "content": sec_body,
                }
            )
            chunk_idx += 1
        else:
            start = 0
            step = max(1, max_chars - overlap_chars)
            while start < len(sec_body):
                piece = sec_body[start : start + max_chars].strip()
                if piece:
                    chunks.append(
                        {
                            "document_name": document_name,
                            "section_title": sec_title,
                            "chunk_index": chunk_idx,
                            "content": piece,
                        }
                    )
                    chunk_idx += 1
                start += step

    return chunks


def ingest_directory(data_dir: Path) -> int:
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Policy directory not found: {data_dir}")

    files = sorted(
        [p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}]
    )
    if not files:
        raise ValueError(f"No .md or .txt policy files found in {data_dir}")

    init_db()
    all_chunks: list[dict] = []

    for file_path in files:
        content = file_path.read_text(encoding="utf-8")
        doc_chunks = parse_markdown_into_chunks(content, document_name=file_path.name)
        all_chunks.extend(doc_chunks)

    texts = [item["content"] for item in all_chunks]
    vectors = embed_texts(texts)

    with SessionLocal() as db:
        for item, vector in zip(all_chunks, vectors):
            stmt = (
                insert(PolicyChunk)
                .values(
                    document_name=item["document_name"],
                    section_title=item["section_title"],
                    chunk_index=item["chunk_index"],
                    content=item["content"],
                    embedding=vector,
                )
                .on_conflict_do_update(
                    constraint="uq_policy_doc_chunk",
                    set_={
                        "section_title": item["section_title"],
                        "content": item["content"],
                        "embedding": vector,
                    },
                )
            )
            db.execute(stmt)
        db.commit()

    return len(all_chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest insurance policy documents into PostgreSQL + pgvector.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/sample_policies"),
        help="Path to directory containing policy .md/.txt files.",
    )
    args = parser.parse_args()
    count = ingest_directory(args.data_dir)
    print(f"Ingestion complete using '{settings.embedding_model}'. Upserted {count} chunks.")


if __name__ == "__main__":
    main()
