# Hybrid Graph-RAG & Stateful Agent Harness

> **Status:** In Progress — prototyping a hybrid retrieval and guarded agent workflow over TLS and cryptographic RFCs.

Multi-hop questions in protocol specifications (e.g., tracing cross-references between handshake rules, extensions, cipher suites, and deprecation notes) frequently break flat top-$k$ vector retrieval. This repository is a small, inspectable harness for comparing retrieval modes, validating Cypher queries before execution, and logging failure modes instead of hiding them.

## Planned Architecture

1. **Corpus & Ingestion (`data/`, `ingest/`)**
   - Small, frozen slice of public TLS and cryptography RFCs (plus section/reference metadata).
   - Chunking with section/RFC identifiers preserved so citations stay traceable.
2. **Dual Retrieval (`retrieval/`)**
   - **Vector baseline:** Dense embeddings over RFC chunks.
   - **Graph / Hybrid:** Neo4j knowledge graph (RFCs, sections, terms, cross-references) paired with vector candidate lookup.
3. **Stateful Agent Harness (`graph/` or `agent/`)**
   - LangGraph-style state machine with explicit routing, schema checks, and bounded retries.
   - Read-only Cypher validation and dry-run (`EXPLAIN`) checks prior to execution to catch malformed or unsafe queries early.
4. **Evaluation & Failure Logs (`failures/`)**
   - Fixed question set comparing vector-only vs. hybrid retrieval.
   - Structured records of missed hops, entity collisions, bad citations, latency, and token/API overhead.
