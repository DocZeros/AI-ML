"""Skim Mode: structured Section Brief reader built on top of AgentHarness."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

NORMATIVE_RE = re.compile(
    r"\b(MUST\s+NOT|MUST|SHALL\s+NOT|SHALL|SHOULD\s+NOT|SHOULD|REQUIRED|DEPRECATED|OBSOLETE)\b",
    re.IGNORECASE,
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class SectionAnchor(BaseModel):
    chunk_id: str
    rfc: str
    section: str
    title: str
    tldr: str
    retrieval_source: str = "vector"


class NormativeCallout(BaseModel):
    chunk_id: str
    level: str
    text: str


class HopLink(BaseModel):
    source_id: str
    relation: str
    target_id: str


class SkimBrief(BaseModel):
    question: str
    route: str
    cypher_valid: bool
    anchors: list[SectionAnchor] = Field(default_factory=list)
    normative_callouts: list[NormativeCallout] = Field(default_factory=list)
    hop_trails: list[HopLink] = Field(default_factory=list)
    conflict_flags: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


def _extract_tldr(text: str, max_chars: int = 200) -> str:
    cleaned = " ".join(text.split())
    if not cleaned:
        return "(No body text in this section.)"
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0] + "..."


def _extract_normative(chunk: dict[str, Any], limit: int = 3) -> list[NormativeCallout]:
    callouts: list[NormativeCallout] = []
    text = " ".join(chunk.get("text", "").split())
    for sent in SENTENCE_SPLIT_RE.split(text):
        m = NORMATIVE_RE.search(sent)
        if m:
            callouts.append(
                NormativeCallout(
                    chunk_id=chunk["id"],
                    level=m.group(1).upper(),
                    text=sent[:240],
                )
            )
            if len(callouts) >= limit:
                break
    return callouts


def build_skim_brief(
    question: str,
    route: str,
    cypher_valid: bool,
    retrieved_chunks: list[dict[str, Any]],
    errors: list[str],
    latency_ms: float,
) -> SkimBrief:
    """Transform retrieved chunks and harness state into a structured SkimBrief."""
    anchors: list[SectionAnchor] = []
    normative_callouts: list[NormativeCallout] = []
    hop_trails: list[HopLink] = []
    seen_hops: set[tuple[str, str, str]] = set()
    conflict_flags: list[str] = []

    rfcs_seen: set[str] = set()
    has_deprecation = False

    for ck in retrieved_chunks:
        rfcs_seen.add(ck["rfc"])
        anchors.append(
            SectionAnchor(
                chunk_id=ck["id"],
                rfc=ck["rfc"],
                section=ck["section"],
                title=ck["title"],
                tldr=_extract_tldr(ck.get("text", "")),
                retrieval_source=ck.get("retrieval_source", "vector"),
            )
        )
        callouts = _extract_normative(ck)
        normative_callouts.extend(callouts)
        if any(c.level in ("DEPRECATED", "OBSOLETE") for c in callouts):
            has_deprecation = True

        edges = ck.get("edges", {})
        for target_sec in edges.get("cites_section", [])[:4]:
            key = (ck["id"], "CITES_SECTION", target_sec)
            if key not in seen_hops:
                seen_hops.add(key)
                hop_trails.append(HopLink(source_id=ck["id"], relation="CITES_SECTION", target_id=target_sec))
        for target_rfc in edges.get("cites_rfc", [])[:4]:
            if target_rfc != ck["rfc"]:
                key = (ck["id"], "CITES_RFC", target_rfc)
                if key not in seen_hops:
                    seen_hops.add(key)
                    hop_trails.append(HopLink(source_id=ck["id"], relation="CITES_RFC", target_id=target_rfc))

    if len(rfcs_seen) > 1:
        conflict_flags.append(
            f"Multi-RFC overlap: retrieved sections span {sorted(rfcs_seen)}; verify version/profile precedence."
        )
    if has_deprecation:
        conflict_flags.append(
            "Deprecation/obsolescence rule detected in retrieved sections; check whether older behavior is overridden."
        )
    if not cypher_valid and route == "hybrid_graph":
        conflict_flags.append("Cypher guard failed; fell back to vector + graph neighborhood.")
    if errors:
        conflict_flags.extend(errors)

    return SkimBrief(
        question=question,
        route=route,
        cypher_valid=cypher_valid,
        anchors=anchors,
        normative_callouts=normative_callouts,
        hop_trails=hop_trails,
        conflict_flags=conflict_flags,
        latency_ms=latency_ms,
    )


def main() -> None:
    src_dir = Path(__file__).resolve().parent.parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from agent.harness import AgentHarness
    from retrieval.vector import load_chunks

    parser = argparse.ArgumentParser(description="Run RFSee in Skim Mode (Section Brief reader).")
    parser.add_argument("--question", required=True, help="Protocol question to skim.")
    parser.add_argument("--chunks", type=Path, default=Path("src/data/processed/graph_chunks.jsonl"))
    parser.add_argument("--mode", choices=["vector", "hybrid"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    harness = AgentHarness(chunks)
    brief = harness.run_skim(args.question, mode=args.mode, top_k=args.top_k)
    print(json.dumps(brief.model_dump(), indent=2))


if __name__ == "__main__":
    main()
