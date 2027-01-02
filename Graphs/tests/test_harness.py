import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent.cypher_guard import validate_and_explain_cypher
from agent.harness import AgentHarness


SAMPLE_CHUNKS = [
    {
        "id": "RFC 8446:4.2.1",
        "rfc": "RFC 8446",
        "section": "4.2.1",
        "title": "Supported Versions",
        "text": "The supported_versions extension is used by the client to indicate which versions of TLS it supports.",
        "edges": {"cites_rfc": ["RFC 8448"], "cites_section": ["RFC 8446:4.1.2"]},
    },
    {
        "id": "RFC 8446:4.1.2",
        "rfc": "RFC 8446",
        "section": "4.1.2",
        "title": "Client Hello",
        "text": "If the server does not support any of the client's supported_versions, it aborts the handshake.",
        "edges": {"cites_rfc": [], "cites_section": []},
    },
    {
        "id": "RFC 8996:1",
        "rfc": "RFC 8996",
        "section": "1",
        "title": "Introduction",
        "text": "TLS 1.0 and TLS 1.1 are formally deprecated. Implementations must use TLS 1.2 or TLS 1.3.",
        "edges": {"cites_rfc": ["RFC 8446"], "cites_section": []},
    },
]


def test_cypher_guard_allows_valid_read_only():
    res = validate_and_explain_cypher(
        "MATCH (s:Section)-[:CITES_SECTION]->(t:Section) RETURN s.id, t.id LIMIT 5"
    )
    assert res.valid is True
    assert res.is_read_only is True
    assert res.errors == []
    assert any("EXPLAIN_DRY_RUN" in line for line in res.explain_plan)


def test_cypher_guard_blocks_mutations():
    res = validate_and_explain_cypher("MATCH (n:Section) DETACH DELETE n")
    assert res.valid is False
    assert res.is_read_only is False
    assert any("DELETE" in err or "DETACH" in err for err in res.errors)


def test_cypher_guard_blocks_unknown_label():
    res = validate_and_explain_cypher("MATCH (n:SecretNode) RETURN n")
    assert res.valid is False
    assert any("Unknown node label" in err for err in res.errors)


def test_agent_harness_vector_and_hybrid():
    harness = AgentHarness(SAMPLE_CHUNKS)
    vec_state = harness.run("Why do we need supported_versions?", mode="vector", top_k=2)
    assert vec_state.route == "vector_only"
    assert len(vec_state.retrieved_chunks) > 0

    hyb_state = harness.run("What does RFC 8446 Section 4.2.1 say?", mode="hybrid", top_k=2)
    assert hyb_state.route == "hybrid_graph"
    assert hyb_state.cypher_valid is True
    assert any(c["id"] == "RFC 8446:4.2.1" for c in hyb_state.retrieved_chunks)


def test_skim_mode_brief():
    harness = AgentHarness(SAMPLE_CHUNKS)
    brief = harness.run_skim("Which TLS versions are deprecated in RFC 8996?", mode="hybrid", top_k=2)
    assert brief.route == "hybrid_graph"
    assert brief.cypher_valid is True
    assert len(brief.anchors) > 0
    assert any(c.level == "DEPRECATED" for c in brief.normative_callouts)
    assert any(h.relation in ("CITES_RFC", "CITES_SECTION") for h in brief.hop_trails)
    assert any("Deprecation" in flag or "Multi-RFC" in flag for flag in brief.conflict_flags)
