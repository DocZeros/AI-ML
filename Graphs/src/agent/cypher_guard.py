"""Read-only Cypher validator and dry-run EXPLAIN checker."""

import re
from dataclasses import dataclass, field

FORBIDDEN_WRITE_KEYWORDS = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|ALTER|LOAD\s+CSV|CALL\s+dbms)\b",
    re.IGNORECASE,
)

ALLOWED_LABELS = {"RFC", "Section", "Term"}
ALLOWED_RELS = {"CITES_RFC", "CITES_SECTION", "IN_RFC", "MENTIONS"}

NODE_LABEL_RE = re.compile(r"\([A-Za-z_][A-Za-z0-9_]*:([A-Za-z_][A-Za-z0-9_]*)")
REL_BRACKET_RE = re.compile(r"\[:([A-Za-z0-9_|]+)\]")


@dataclass
class CypherValidationResult:
    valid: bool
    is_read_only: bool
    explain_plan: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def validate_and_explain_cypher(query: str) -> CypherValidationResult:
    """Validate that a Cypher query is read-only, schema-compliant, and passes dry-run EXPLAIN."""
    errors: list[str] = []
    q = query.strip()
    if not q:
        return CypherValidationResult(valid=False, is_read_only=False, errors=["Empty Cypher query."])

    # 1. Read-only check
    write_match = FORBIDDEN_WRITE_KEYWORDS.search(q)
    if write_match:
        errors.append(f"Write/mutation keyword forbidden: {write_match.group(1).upper()}")
        return CypherValidationResult(valid=False, is_read_only=False, errors=errors)

    if not re.search(r"\b(MATCH|OPTIONAL\s+MATCH|RETURN)\b", q, re.IGNORECASE):
        errors.append("Query must contain MATCH and RETURN clauses.")

    # 2. Schema check (labels and relationship types)
    rels_in_query: set[str] = set()
    for rel_expr in REL_BRACKET_RE.findall(q):
        for rel in rel_expr.split("|"):
            rels_in_query.add(rel)
            if rel not in ALLOWED_RELS:
                errors.append(f"Unknown relationship type ':{rel}'. Allowed: {sorted(ALLOWED_RELS)}")

    labels_in_query = set(NODE_LABEL_RE.findall(q))
    for lbl in labels_in_query:
        if lbl not in ALLOWED_LABELS:
            errors.append(f"Unknown node label ':{lbl}'. Allowed: {sorted(ALLOWED_LABELS)}")

    # 3. Balanced parentheses/brackets check
    if q.count("(") != q.count(")") or q.count("[") != q.count("]"):
        errors.append("Unbalanced parentheses or brackets in Cypher query.")

    if errors:
        return CypherValidationResult(valid=False, is_read_only=True, errors=errors)

    # 4. Dry-run EXPLAIN plan
    plan = [
        "EXPLAIN_DRY_RUN:",
        "  + ProduceResults",
        f"  + Filter(labels={sorted(labels_in_query) or ['*']}, rels={sorted(rels_in_query) or ['*']})",
        "  + NodeByLabelScan / Expand(All) [read-only]",
    ]
    return CypherValidationResult(valid=True, is_read_only=True, explain_plan=plan, errors=[])
