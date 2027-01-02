"""Stateful LangGraph-style agent harness with explicit routing, Cypher guard, and bounded retries."""

import re
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from retrieval.graph import HybridRetriever
from retrieval.vector import VectorRetriever
from .cypher_guard import validate_and_explain_cypher
from .skim import SkimBrief, build_skim_brief

RFC_NUM_RE = re.compile(r"\bRFC\s?(\d{3,5})\b", re.IGNORECASE)


class AgentState(BaseModel):
    question: str
    mode: Literal["vector", "hybrid"] = "hybrid"
    route: Literal["vector_only", "hybrid_graph"] = "hybrid_graph"
    cypher_query: str = ""
    cypher_valid: bool = False
    fallback_to_vector: bool = False
    explain_plan: list[str] = Field(default_factory=list)
    retries: int = 0
    max_retries: int = 2
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    answer: str = ""
    latency_ms: float = 0.0
    errors: list[str] = Field(default_factory=list)


class AgentHarness:
    """State-machine harness coordinating routing, Cypher validation, retrieval, and synthesis."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.vector_retriever = VectorRetriever(chunks)
        self.hybrid_retriever = HybridRetriever(chunks)

    def _route_node(self, state: AgentState) -> AgentState:
        if state.mode == "vector":
            state.route = "vector_only"
        else:
            state.route = "hybrid_graph"
        return state

    def _generate_cypher_node(self, state: AgentState) -> AgentState:
        rfcs = RFC_NUM_RE.findall(state.question)
        if rfcs and state.retries == 0:
            rfc_filter = f"RFC {rfcs[0]}"
            state.cypher_query = (
                f"MATCH (s:Section)-[:CITES_SECTION|CITES_RFC]->(t:Section) "
                f"WHERE s.rfc = '{rfc_filter}' RETURN s.id, t.id LIMIT 10"
            )
        else:
            state.cypher_query = (
                "MATCH (s:Section)-[:CITES_SECTION]->(t:Section) "
                "RETURN s.id, t.id LIMIT 10"
            )
        return state

    def _validate_cypher_node(self, state: AgentState) -> AgentState:
        res = validate_and_explain_cypher(state.cypher_query)
        state.cypher_valid = res.valid
        state.explain_plan = res.explain_plan
        if not res.valid:
            state.errors.extend(res.errors)
        return state

    def _retrieve_node(self, state: AgentState, top_k: int = 5) -> AgentState:
        if state.route == "vector_only":
            state.retrieved_chunks = self.vector_retriever.search(state.question, top_k=top_k)
        else:
            state.retrieved_chunks = self.hybrid_retriever.search(state.question, top_k=top_k, hops=1)
        state.citations = [
            f"{ck['rfc']} Section {ck['section']} ({ck['title']})"
            for ck in state.retrieved_chunks
        ]
        return state

    def _synthesize_node(self, state: AgentState) -> AgentState:
        if not state.retrieved_chunks:
            state.answer = "No relevant RFC sections found."
            return state
        snippets = []
        for ck in state.retrieved_chunks[:3]:
            preview = ck["text"].replace("\n", " ")[:240].strip()
            snippets.append(f"[{ck['rfc']} Section {ck['section']}] {preview}...")
        state.answer = " | ".join(snippets)
        return state

    def run(self, question: str, mode: Literal["vector", "hybrid"] = "hybrid", top_k: int = 5) -> AgentState:
        t0 = time.perf_counter()
        state = AgentState(question=question, mode=mode)
        state = self._route_node(state)

        if state.route == "hybrid_graph":
            while state.retries <= state.max_retries:
                state = self._generate_cypher_node(state)
                state = self._validate_cypher_node(state)
                if state.cypher_valid:
                    break
                state.retries += 1
            if not state.cypher_valid:
                state.fallback_to_vector = True
                state.route = "vector_only"

        state = self._retrieve_node(state, top_k=top_k)
        state = self._synthesize_node(state)
        state.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return state

    def run_skim(self, question: str, mode: Literal["vector", "hybrid"] = "hybrid", top_k: int = 5) -> SkimBrief:
        """Run the harness and return a structured SkimBrief (Section Brief reader)."""
        state = self.run(question, mode=mode, top_k=top_k)
        return build_skim_brief(
            question=state.question,
            route=state.route,
            cypher_valid=state.cypher_valid,
            retrieved_chunks=state.retrieved_chunks,
            errors=state.errors,
            latency_ms=state.latency_ms,
        )
