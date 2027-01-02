"""Evaluation runner comparing vector-only vs. hybrid retrieval and logging failures."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure src/ is on sys.path when invoked as `python src/eval/run_eval.py`
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent.harness import AgentHarness
from retrieval.vector import load_chunks


def _normalize_ref(ref: str) -> str:
    """Normalize 'RFC 8446 Section 4.3.2' and 'RFC 8446:4.3.2' to 'rfc 8446:4.3.2'."""
    s = " ".join(ref.strip().lower().split())
    return s.replace(" section ", ":")


def _ref_matched(expected_ref: str, retrieved_chunks: list[dict[str, Any]]) -> bool:
    """Check if an expected reference (e.g. 'RFC 8446 Section 4.2.1' or 'RFC 8996') is hit."""
    exp = _normalize_ref(expected_ref)
    for ck in retrieved_chunks:
        rfc_str = ck["rfc"].lower()
        sec_str = f"{ck['rfc']}:{ck['section']}".lower()
        if exp == rfc_str or exp == sec_str or exp in sec_str:
            return True
    return False


def evaluate(
    chunks_path: Path,
    prompts_path: Path,
    failures_out: Path,
    top_k: int = 5,
) -> dict[str, Any]:
    chunks = load_chunks(chunks_path)
    harness = AgentHarness(chunks)

    prompts = [
        json.loads(line)
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    failures_out.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, Any]] = {
        "vector": {"hits": 0, "total_refs": 0, "total_latency_ms": 0.0, "failures": 0},
        "hybrid": {"hits": 0, "total_refs": 0, "total_latency_ms": 0.0, "failures": 0},
    }

    failure_records: list[dict[str, Any]] = []

    for item in prompts:
        qid = item["id"]
        qtype = item["type"]
        question = item["question"]
        expected_refs = item.get("expected_refs", [])

        for mode in ("vector", "hybrid"):
            state = harness.run(question, mode=mode, top_k=top_k)
            matched = [ref for ref in expected_refs if _ref_matched(ref, state.retrieved_chunks)]
            missed = [ref for ref in expected_refs if ref not in matched]

            summary[mode]["hits"] += len(matched)
            summary[mode]["total_refs"] += len(expected_refs)
            summary[mode]["total_latency_ms"] += state.latency_ms

            if missed or state.errors:
                summary[mode]["failures"] += 1
                failure_records.append({
                    "id": qid,
                    "type": qtype,
                    "mode": mode,
                    "question": question,
                    "missed_refs": missed,
                    "retrieved_ids": [c["id"] for c in state.retrieved_chunks],
                    "cypher_valid": state.cypher_valid if mode == "hybrid" else None,
                    "fallback_to_vector": state.fallback_to_vector if mode == "hybrid" else False,
                    "errors": state.errors,
                    "latency_ms": state.latency_ms,
                })

    with failures_out.open("w", encoding="utf-8") as f:
        for rec in failure_records:
            f.write(json.dumps(rec) + "\n")

    for mode in ("vector", "hybrid"):
        tot = summary[mode]["total_refs"] or 1
        summary[mode]["recall"] = round(summary[mode]["hits"] / tot, 3)
        summary[mode]["avg_latency_ms"] = round(
            summary[mode]["total_latency_ms"] / max(len(prompts), 1), 2
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate vector vs hybrid retrieval.")
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("src/data/processed/graph_chunks.jsonl"),
    )
    parser.add_argument("--prompts", type=Path, default=Path("eval/prompts.json"))
    parser.add_argument("--failures", type=Path, default=Path("failures/failure_log.jsonl"))
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    summary = evaluate(args.chunks, args.prompts, args.failures, top_k=args.top_k)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
