import argparse
import json
import re
from pathlib import Path

#some compilations to make stuff better
SEC = re.compile(r"^\s{0,3}(\d+(?:\.\d+)*)\.\s+(.+)$")
RFC = re.compile(r"\bRFC\s?(\d{3,5})\b", re.IGNORECASE)
SECREF = re.compile(r"\bSection\s+(\d+(?:\.\d+)*)\b", re.IGNORECASE)

def prs(path):
    match = re.search(r"rfc(\d+)", path.stem, re.IGNORECASE)
    if match:
        id = f"RFC {match.group(1)}"
    else:
        id = path.stem.upper()

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    chunks = []
    currSec = "0"
    currTitle = "Preamble"
    buffer = []

    def bye():
        tx = "\n".join(buffer).strip()
        citedRFC = sorted({f"RFC {m}" for m in RFC.findall(tx)})
        citedSec = sorted(set(SECREF.findall(tx)))
        chunks.append({
            "id": f"{id}:{currSec}",
            "rfc": id,
            "section": currSec,
            "title": currTitle,
            "text": tx[:4000],
            "edges": {
                "cites_rfc": citedRFC,
                "cites_section": [f"{id}:{s}" for s in citedSec],
            },
        })
    for l in lines:
        m = SEC.match(l)
        if m and len(m.group(2)) < 120:
            bye()
            currSec = m.group(1)
            currTitle = m.group(2).strip()
            buffer = []
        else:
            buffer.append(l)
    bye()
    return chunks

p = argparse.ArgumentParser()
p.add_argument("-corpus", type=Path, required=True)
p.add_argument("-out", type=Path, default=Path("data/processed/graphChunks.jsonl"))
args = p.parse_args()

args.out.parent.mkdir(parents=True, exist_ok=True)
files = sorted(args.corpus.glob("*.txt"))
totChunks = 0
totRfcEdge = 0

with args.out.open("w", encoding="utf-8") as f:
    for path in files:
        for ck in prs(path):
            totChunks += 1
            totRfcEdge += len(ck["edges"]["cites_rfc"])
            f.write(json.dumps(ck) + "\n")
print(f"files={len(files)} chunks={totChunks} rfc_edges={totRfcEdge} out={args.out}")