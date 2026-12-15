import argparse
import inspect
import re
import time
from dataclasses import dataclass

import httpx

import app.llm_client as llm_client
from app.config import settings
from app.database import SessionLocal
from app.rag import retrieve_relevant_chunks, REFUSAL_PREFIX


@dataclass
class EvalCase:
    id: str
    question: str
    expect_answered: bool
    required_keywords: list[str]


TEST_CASES = [
    EvalCase(
        id="DE_WASCHMASCHINE",
        question="Ist ein Wasserschaden durch eine defekte Waschmaschine versichert und wie hoch ist die Selbstbeteiligung?",
        expect_answered=True,
        required_keywords=["150", "Hausrat", "nicht versichert"],
    ),
    EvalCase(
        id="EN_APPLIANCE_REPAIR",
        question="Does the policy pay to repair a broken washing machine if no water leaked?",
        expect_answered=True,
        required_keywords=["excluded", "repair", "replace"],
    ),
    EvalCase(
        id="DE_REFUSAL_DRONE",
        question="Deckt die Versicherung Schäden durch einen Absturz meiner Kameradrohne im Ausland?",
        expect_answered=False,
        required_keywords=[],
    ),
    EvalCase(
        id="DE_STORM_THRESHOLD",
        question="Ab welcher Windstärke sind Sturmschäden versichert?",
        expect_answered=True,
        required_keywords=["8"],
    ),
]


def get_system_prompt() -> str:
    # Skúsi nájsť reťazec systémového promptu v app.llm_client, inak použije bezpečnú predvolenú inštrukciu
    for attr_name in dir(llm_client):
        if "PROMPT" in attr_name.upper():
            val = getattr(llm_client, attr_name)
            if isinstance(val, str) and val.strip():
                return val

    src = inspect.getsource(llm_client)
    match = re.search(r'system\s*=\s*("""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"[^"]*"|\'[^\']*\')', src)
    if match:
        return eval(match.group(1))

    return (
        "You are an insurance policy assistant. Answer strictly using the provided policy context. "
        f"If the context does not contain enough information, start your reply with {REFUSAL_PREFIX}."
    )


def build_context_from_rows(matched_rows: list) -> str:
    blocks: list[str] = []
    for chunk, distance in matched_rows:
        similarity = round(max(0.0, 1.0 - distance), 4)
        blocks.append(
            f"[Document: {chunk.document_name} | Section: {chunk.section_title} | "
            f"Chunk #{chunk.chunk_index} | similarity={similarity}]\n{chunk.content}"
        )
    return "\n\n---\n\n".join(blocks)


def call_claude_with_usage(
    api_key: str,
    model: str,
    system_prompt: str,
    question: str,
    context_text: str,
) -> tuple[str, int, int, float]:
    user_content = (
        f"Question:\n{question}\n\n"
        f"Policy Excerpts:\n{context_text}\n\n"
        "Answer only based on the excerpts above."
    )
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": 700,
        "temperature": 0.0,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_content}],
    }

    t0 = time.perf_counter()
    with httpx.Client(timeout=60.0) as client:
        resp = client.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    answer = "".join(
        block.get("text", "")
        for block in data.get("content", [])
        if block.get("type") == "text"
    ).strip()

    usage = data.get("usage", {})
    in_tokens = int(usage.get("input_tokens", 0))
    out_tokens = int(usage.get("output_tokens", 0))
    return answer, in_tokens, out_tokens, gen_ms


def run_single(api_key: str, system_prompt: str, model: str, case: EvalCase) -> dict:
    with SessionLocal() as db:
        matched_rows, retrieval_ms = retrieve_relevant_chunks(
            db=db,
            question=case.question,
            top_k=settings.top_k_chunks,
            max_distance=settings.max_cosine_distance,
        )

    if not matched_rows:
        return {
            "case": case.id,
            "model": model,
            "answered": False,
            "exp_ok": (False == case.expect_answered),
            "kw_score": "N/A",
            "ret_ms": round(retrieval_ms, 1),
            "gen_ms": 0.0,
            "in_tok": 0,
            "out_tok": 0,
            "tot_tok": 0,
            "preview": "No chunks within similarity threshold.",
        }

    context_text = build_context_from_rows(matched_rows)
    answer, in_tok, out_tok, gen_ms = call_claude_with_usage(
        api_key=api_key,
        model=model,
        system_prompt=system_prompt,
        question=case.question,
        context_text=context_text,
    )

    answered = not answer.upper().startswith(REFUSAL_PREFIX)
    kw_hits = sum(1 for kw in case.required_keywords if kw.lower() in answer.lower())
    kw_total = len(case.required_keywords)

    return {
        "case": case.id,
        "model": model,
        "answered": answered,
        "exp_ok": (answered == case.expect_answered),
        "kw_score": f"{kw_hits}/{kw_total}" if kw_total else "N/A",
        "ret_ms": round(retrieval_ms, 1),
        "gen_ms": gen_ms,
        "in_tok": in_tok,
        "out_tok": out_tok,
        "tot_tok": in_tok + out_tok,
        "preview": answer.replace("\n", " ")[:95] + "...",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark two Claude models with token usage.")
    parser.add_argument("--model-a", default="claude-haiku-4-5", help="First Claude model ID")
    parser.add_argument("--model-b", default="claude-sonnet-4-6", help="Second Claude model ID")
    args = parser.parse_args()

    api_key = getattr(settings, "anthropic_api_key", None)
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing in settings.")

    system_prompt = get_system_prompt()

    # Warm-up embedding modelu mimo merania
    with SessionLocal() as db:
        retrieve_relevant_chunks(
            db=db,
            question="warmup",
            top_k=settings.top_k_chunks,
            max_distance=settings.max_cosine_distance,
        )

    results = []
    for model in [args.model_a, args.model_b]:
        print(f"Running benchmark for: {model} ...")
        for case in TEST_CASES:
            results.append(run_single(api_key, system_prompt, model, case))

    print("\n" + "=" * 136)
    print(
        f"{'CASE':<20} | {'MODEL':<18} | {'ANS':<5} | {'EXP':<5} | {'KW':<7} | "
        f"{'GEN(ms)':<8} | {'IN':<6} | {'OUT':<6} | {'TOT':<6} | PREVIEW"
    )
    print("=" * 136)
    for r in results:
        print(
            f"{r['case']:<20} | {r['model']:<18} | {str(r['answered']):<5} | "
            f"{str(r['exp_ok']):<5} | {r['kw_score']:<7} | {r['gen_ms']:<8} | "
            f"{r['in_tok']:<6} | {r['out_tok']:<6} | {r['tot_tok']:<6} | {r['preview']}"
        )

    print("\n--- Súhrn tokenov a priemerného času generovania podľa modelu ---")
    for model in [args.model_a, args.model_b]:
        subset = [r for r in results if r["model"] == model]
        sum_in = sum(r["in_tok"] for r in subset)
        sum_out = sum(r["out_tok"] for r in subset)
        avg_gen = round(sum(r["gen_ms"] for r in subset) / max(1, len(subset)), 1)
        print(
            f"{model:<18}: avg_gen={avg_gen} ms | total_in={sum_in} | "
            f"total_out={sum_out} | total_tokens={sum_in + sum_out}"
        )


if __name__ == "__main__":
    main()
