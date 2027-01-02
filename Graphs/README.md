# RFSee
## Hybrid Graph-RAG & Stateful Agent Harness

[![RFSee CI](https://github.com/DocZeros/AI-ML/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DocZeros/AI-ML/actions/workflows/ci.yml)    
TL;DR - I made this tool a while back when working for an internship in order to read cryptographic RFCs for my own understanding. These documents are generally very verbose, but contain important information such as the main details of protocols and how they are implemented.
    
It ingests RFCs (some of the RFCs I was reading are in data/rfcSample/), creates both vector baseline (TF-IDF index) and hybrid baseline, and allows you to read for missing hops and flag ambiguities.   

## How to Run It
All commands below assume your working directory is `Graphs/`:  
### A. Ingest RFCs into Graph Chunks
Parses raw `.txt` RFCs in `data/rfcSample/` into section-level chunks with `cites_rfc` and `cites_section` edges:
```bash
python src/input.py -corpus data/rfcSample -out src/data/processed/graph_chunks.jsonl
```

### B. Run the Evaluation Harness
Compares `vector` vs. `hybrid` retrieval across `eval/prompts.json` and writes missed-hop / error records to `failures/failure_log.jsonl`:
```bash
python src/eval/run_eval.py
```

### C. Run Skim Mode (Section Brief Reader)
```bash
python src/agent/skim.py --question "Which TLS versions are formally deprecated by RFC 8996?"
```

### D. Run Unit Tests
```bash
pytest tests/test_harness.py -v
```
## How It Works & Overall Logic

1. **Corpus & Ingestion (`src/input.py`)**:
   - Splits each RFC by numbered section headers (`1.`, `4.2.1.`, etc.) while preserving `rfc`, `section`, and `title` metadata for traceable citations.
   - Extracts outgoing `cites_rfc` and `cites_section` edges using regexes so cross-references become explicit graph links.

2. **Dual Retrieval (`src/retrieval/`)**:
   - **Vector Baseline (`VectorRetriever`)**: Builds a TF-IDF index (1–2 n-grams, English stop-words) over each chunk's header + text and ranks by cosine similarity.
   - **Hybrid (`HybridRetriever`)**:
     1. Checks for explicit `RFC <num>` / `Section <num>` mentions in the query.
     2. Fetches top-k vector candidates.
     3. Expands the top vector hits along `CITES_SECTION` and `CITES_RFC` edges in `KnowledgeGraph` (1-hop traversal) to surface cross-referenced sections that flat vector search misses.

3. **Stateful Agent Harness & Cypher Guard (`src/agent/`)**:
   - `AgentHarness` runs a deterministic state machine (`AgentState`):
     `route_node` → (if `hybrid_graph`: `generate_cypher_node` → `validate_cypher_node` with bounded retries `max_retries=2`) → `retrieve_node` → `synthesize_node`.
   - `validate_and_explain_cypher` enforces **read-only** Cypher (blocking `CREATE`, `MERGE`, `DELETE`, `SET`, `DROP`, `CALL dbms`, etc.), checks node labels (`RFC`, `Section`, `Term`) and relationship types (`CITES_RFC`, `CITES_SECTION`, `IN_RFC`, `MENTIONS`), verifies balanced brackets, and produces a dry-run `EXPLAIN` plan before any query is accepted.

4. **Skim Mode (`src/agent/skim.py`)**:
   - `AgentHarness.run_skim(...)` runs the same hybrid retrieval and read-only Cypher guard, then structures the output into a `SkimBrief`:
     - **TL;DR + anchors**: Short section summaries (`SectionAnchor`) linked to source RFC section IDs.
     - **Normative callouts**: Extracts `MUST` / `MUST NOT` / `SHOULD` / `SHALL` / `DEPRECATED` / `OBSOLETE` statements (`NormativeCallout`) separately from background text.
     - **Hop trails**: Explicit `CITES_SECTION` and `CITES_RFC` links (`HopLink`) for following dependency chains.
     - **Conflict & ambiguity flags**: Surfaces multi-RFC overlaps, deprecation overrides, and Cypher fallback/validation errors instead of blending them.

5. **Evaluation & Failure Logging (`src/eval/run_eval.py`)**:
   - Runs every question in `eval/prompts.json` in both `vector` and `hybrid` modes.
   - Computes reference recall (`hits / total_refs`) and average latency (`ms`), and logs any missed expected references or validation errors to `failures/failure_log.jsonl`.
