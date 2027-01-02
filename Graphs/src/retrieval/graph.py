"""In-memory Knowledge Graph and Hybrid (Vector + Graph) retriever over RFCs."""

import re
from collections import defaultdict
from typing import Any

from .vector import VectorRetriever

RFC_REF_RE = re.compile(r"\bRFC\s?(\d{3,5})\b", re.IGNORECASE)
SEC_REF_RE = re.compile(r"\bSection\s+(\d+(?:\.\d+)*)\b", re.IGNORECASE)


class KnowledgeGraph:
    """In-memory graph of RFCs, Sections, and cross-reference edges."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.by_rfc: dict[str, list[str]] = defaultdict(list)
        self.out_edges: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.in_edges: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self._build(chunks)

    def _build(self, chunks: list[dict[str, Any]]) -> None:
        for ck in chunks:
            nid = ck["id"]
            self.nodes[nid] = ck
            self.by_rfc[ck["rfc"]].append(nid)

        for ck in chunks:
            src = ck["id"]
            edges = ck.get("edges", {})
            for target_sec in edges.get("cites_section", []):
                if target_sec in self.nodes and target_sec != src:
                    self.out_edges[src].append(("CITES_SECTION", target_sec))
                    self.in_edges[target_sec].append(("CITES_SECTION", src))
            for target_rfc in edges.get("cites_rfc", []):
                if target_rfc != ck["rfc"] and target_rfc in self.by_rfc:
                    for target_nid in self.by_rfc[target_rfc][:3]:
                        self.out_edges[src].append(("CITES_RFC", target_nid))
                        self.in_edges[target_nid].append(("CITES_RFC", src))

    def neighbors(self, node_id: str, max_hops: int = 1) -> list[dict[str, Any]]:
        """Return neighboring chunks within `max_hops`."""
        visited = {node_id}
        frontier = [node_id]
        found: list[dict[str, Any]] = []
        for _ in range(max_hops):
            next_frontier: list[str] = []
            for curr in frontier:
                for rel, nbr in self.out_edges.get(curr, []) + self.in_edges.get(curr, []):
                    if nbr not in visited and nbr in self.nodes:
                        visited.add(nbr)
                        next_frontier.append(nbr)
                        node_copy = dict(self.nodes[nbr])
                        node_copy["retrieval_source"] = f"graph:{rel}"
                        found.append(node_copy)
            frontier = next_frontier
        return found


class HybridRetriever:
    """Combines vector candidate lookup with knowledge-graph cross-reference expansion."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.vector = VectorRetriever(chunks)
        self.graph = KnowledgeGraph(chunks)

    def _explicit_ref_hits(self, query: str) -> list[dict[str, Any]]:
        """Extract explicit RFC/Section mentions in the query and fetch matching nodes."""
        rfcs = [f"RFC {m}" for m in RFC_REF_RE.findall(query)]
        secs = SEC_REF_RE.findall(query)
        hits: list[dict[str, Any]] = []
        for rfc in rfcs:
            for sec in secs:
                nid = f"{rfc}:{sec}"
                if nid in self.graph.nodes:
                    ck = dict(self.graph.nodes[nid])
                    ck["score"] = 1.0
                    ck["retrieval_source"] = "graph:explicit_ref"
                    hits.append(ck)
        return hits

    def search(self, query: str, top_k: int = 5, hops: int = 1) -> list[dict[str, Any]]:
        """Retrieve vector candidates, expand via graph edges, and deduplicate."""
        seen: set[str] = set()
        results: list[dict[str, Any]] = []

        for ck in self._explicit_ref_hits(query):
            if ck["id"] not in seen:
                seen.add(ck["id"])
                results.append(ck)

        vec_hits = self.vector.search(query, top_k=top_k)
        for ck in vec_hits:
            if ck["id"] not in seen:
                seen.add(ck["id"])
                results.append(ck)

        # Expand top 2 vector hits along graph edges
        for ck in vec_hits[:2]:
            for nbr in self.graph.neighbors(ck["id"], max_hops=hops):
                if nbr["id"] not in seen:
                    seen.add(nbr["id"])
                    nbr["score"] = ck.get("score", 0.5) * 0.75
                    results.append(nbr)

        return results[: top_k + 3]
