"""Build nested source-bound CPT budgets with round-robin document caps."""
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
import re

from tokenizers import Tokenizer

BUDGETS = (10_000, 50_000, 100_000)
PER_DOCUMENT = 6000
WIDTH = 160
EDITORIAL = re.compile(r"в\s+ред\.|утратил[аи]? силу|редакци[яию]", re.I)


def novel(tokens, index):
    signatures = {tuple(tokens[i:i+5]) for i in range(len(tokens)-4)}
    # Take deterministic anchors to avoid a full pairwise scan of long acts.
    anchors = sorted(signatures)[:8]
    matches = {seen for anchor in anchors for seen in index[anchor]}
    if any(len(signatures & prior) >= .9 * len(signatures | prior) for prior in matches):
        return False
    frozen = frozenset(signatures)
    for anchor in anchors:
        index[anchor].add(frozen)
    return True


def clip(row, size):
    used = min(size, len(row["tokens"]))
    return {**{k: val for k, val in row.items() if k != "token_ends"},
            "tokens": row["tokens"][:used], "end": row["token_ends"][used-1]}


def main():
    source = Path("data-v8/cpt-pilot.jsonl")
    tokenizer = Tokenizer.from_file("model-meta/tokenizer.json")
    docs = [json.loads(line) for line in source.open()]
    docs.sort(key=lambda row: (row["kind"] == "Договор", row["id"]))
    output = Path("data-v10")
    output.mkdir(exist_ok=True)
    queues = deque()
    exact = set()
    editorial = Counter()
    near_index = defaultdict(set)
    near_removed = 0
    for doc in docs:
        text = doc["text"]
        if sha256(text.encode()).hexdigest() != doc["text_sha256"]:
            raise ValueError(f"Unverified source {doc['id']}")
        parts = []
        for match in re.finditer(r"[^\n]+", text):
            line = match.group()
            if EDITORIAL.search(line):
                editorial[doc["id"]] += 1
                continue
            fingerprint = sha256(" ".join(line.lower().split()).encode()).digest()
            if fingerprint in exact:
                continue
            exact.add(fingerprint)
            encoded = tokenizer.encode(line, add_special_tokens=False)
            for offset in range(0, len(encoded.ids), WIDTH):
                tokens = encoded.ids[offset:offset+WIDTH]
                if len(tokens) < 16:
                    continue
                if not novel(tokens, near_index):
                    near_removed += 1
                    continue
                ends = [match.start()+edge[1] for edge in encoded.offsets[offset:offset+len(tokens)]]
                a = match.start() + encoded.offsets[offset][0]
                b = match.start() + encoded.offsets[offset + len(tokens)-1][1]
                parts.append({"id": doc["id"], "family": doc["family"], "kind": doc["kind"],
                              "source_sha256": doc["text_sha256"], "url": doc["url"],
                              "start": a, "end": b, "tokens": tokens, "token_ends": ends})
        queues.append((doc["id"], iter(parts)))
    per_doc = Counter()
    rows = []
    total = 0
    while queues and total < BUDGETS[-1]:
        identifier, pending = queues.popleft()
        for row in pending:
            remaining = min(PER_DOCUMENT-per_doc[identifier], BUDGETS[-1]-total)
            if remaining <= 0:
                break
            rows.append({**row, "tokens": row["tokens"][:remaining]})
            used = len(rows[-1]["tokens"])
            per_doc[identifier] += used
            total += used
            queues.append((identifier, pending))
            break
    reports = []
    for budget in BUDGETS:
        path = output / f"cpt-{budget}.jsonl"
        remaining = budget
        counts = Counter()
        types = Counter()
        with path.open("w") as stream:
            for row in rows:
                if remaining <= 0:
                    break
                chunk = clip(row, remaining)
                size = len(chunk["tokens"])
                remaining -= size
                counts[row["id"]] += size
                types[row["kind"]] += size
                stream.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        reports.append({"budget": budget, "tokens": budget-remaining, "documents": len(counts),
                        "max_document_tokens": max(counts.values(), default=0), "kinds": types,
                        "sha256": sha256(path.read_bytes()).hexdigest()})
    Path("reports/v10-cpt-balance.json").write_text(json.dumps({
        "pilot": reports, "exact_normalized_line_dedup": True,
        "lexical_near_duplicates_removed": near_removed, "semantic_paraphrase_dedup": "pending",
        "editorial_lines_excluded": sum(editorial.values()), "source_sha256": sha256(source.read_bytes()).hexdigest(),
    }, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
