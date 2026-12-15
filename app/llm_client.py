import httpx

from app.config import settings

SYSTEM_PROMPT = """You are a strict insurance policy assistant.
Answer ONLY using the provided policy excerpts below.
Rules:
1. Never use outside knowledge, assumptions, or guesswork.
2. If the provided excerpts do not contain enough information to answer the question reliably, respond with the exact marker REFUSAL: followed by a clear explanation that the provided insurance policy documents do not contain this information.
3. Reply in the same language as the user's question (German, English, or Slovak).
4. Cite the relevant document and section in your answer.
"""


def generate_grounded_answer(
    question: str,
    context_blocks: list[str],
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float | None = None,
) -> str:
    target_model = model or settings.anthropic_model
    target_url = (base_url or settings.anthropic_base_url).rstrip("/")
    token = api_key if api_key is not None else settings.anthropic_api_key
    timeout = timeout_seconds or settings.llm_timeout_seconds

    if not token:
        raise RuntimeError("Missing ANTHROPIC_API_KEY in environment configuration.")

    formatted_context = "\n\n---\n\n".join(context_blocks)
    user_prompt = (
        f"Policy excerpts:\n{formatted_context}\n\n"
        f"Question: {question}\n\n"
        "Answer strictly from the excerpts above:"
    )

    headers = {
        "x-api-key": token,
        "anthropic-version": settings.anthropic_version,
        "Content-Type": "application/json",
    }

    payload = {
        "model": target_model,
        "max_tokens": 1024,
        "temperature": 0.1,
        "system": SYSTEM_PROMPT,
        "messages": [
            {"role": "user", "content": user_prompt},
        ],
    }

    with httpx.Client(timeout=timeout) as client:
        response = client.post(f"{target_url}/messages", headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()

    content_blocks = data.get("content") or []
    text_parts = [
        block.get("text", "")
        for block in content_blocks
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    content = "\n".join(part for part in text_parts if part).strip()
    if not content:
        raise RuntimeError("Empty response received from Anthropic Claude API.")
    return content
