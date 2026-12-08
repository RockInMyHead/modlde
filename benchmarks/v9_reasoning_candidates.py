"""Select an auditable, family-disjoint queue of public judgments for review."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from benchmarks.audit_external27 import family, read_array
from benchmarks.v6_court_set import DISPOSITION, OUTCOME_GROUPS, PARTY, RIGHT_OF_REVIEW

OPPOSITION = re.compile(r"\b(?:возражал[аи]?|возражали|возражения|не согласил(?:ся|ась|ись)|"
                        r"просил[аи]? отказать|иск не признал[аи]?)\b", re.I)


def entry(row):
    text = row["source"]
    if not 2000 <= len(text) <= 100000:
        return None
    markers = list(DISPOSITION.finditer(text))
    if not markers or markers[-1].start() < len(text)*.6:
        return None
    verdict = markers[-1]
    pleading = PARTY.search(text, 0, verdict.start() // 2)
    opposition = OPPOSITION.search(text, 0, verdict.start())
    if not pleading or not opposition:
        return None
    review = RIGHT_OF_REVIEW.search(text, verdict.end())
    stop = review.start() if review else len(text)
    if stop - verdict.end() > 3200:
        return None
    resolution = text[verdict.end():stop]
    outcome = next((name for name, pattern in OUTCOME_GROUPS if pattern.search(resolution)), None)
    if outcome is None:
        return None
    return {"id": row["id"], "case_group": family(text), "category": row["category"],
            "document": text, "source_sha256": sha256(text.encode()).hexdigest(),
            "issue_anchor": pleading.span(), "opposition_anchor": opposition.span(),
            "operative_range": [verdict.end(), stop], "outcome_proposal": outcome,
            "review_state": "requires_independent_full_document_qualification"}


def main():
    dataset = Path("external-eval/sud-resh.json")
    pinned = next(x for x in json.load(open("external-eval/source-manifest.json")) if x["name"] == "sud-resh")
    if sha256(dataset.read_bytes()).hexdigest() != pinned["sha256"]:
        raise ValueError("Court archive changed")
    protected_paths = [Path(p) for p in (
        "data-v6/court/court-100.json", "data-v6/court-full/court-100.json",
        "data-v6/court-reserve/court-105.json", "data-v6/court-qualified.json",
        "data-v8/open-candidates.json", "data-v9/closed-holdout.json",
    )]
    protected = {row["case_group"] for p in protected_paths for row in json.loads(p.read_bytes())["cases"]}
    # Exclude published open evaluation cases using the original source hash,
    # including records whose public index has only a hash-based family label.
    published = {row["original_act_sha256"] for line in Path("external-eval/court-open-review.jsonl").open()
                 if (row := json.loads(line))}
    pool = {}
    for row in read_array(dataset):
        group = family(row["source"])
        if group.startswith("sha256:") or group in protected or group in pool:
            continue
        candidate = entry(row)
        if candidate and candidate["source_sha256"] not in published:
            pool[group] = candidate
    ordered = sorted(pool.values(), key=lambda row: sha256(("v9-train:" + row["case_group"]).encode()).digest())
    limits = {"dismissed": 35, "granted": 35, "mixed_or_partial": 30}
    counts = Counter()
    selected = []
    for row in ordered:
        outcome = row["outcome_proposal"]
        if counts[outcome] < limits.get(outcome, 0):
            selected.append(row)
            counts[outcome] += 1
    dest = Path("data-v9/reasoning-review.jsonl")
    dest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected))
    report = {"source_sha256": pinned["sha256"], "queue_sha256": sha256(dest.read_bytes()).hexdigest(),
              "candidate_count": len(selected), "qualified": 0, "protected_families": len(protected),
              "protected_document_hashes": len(published),
              "proposed_outcomes": counts, "pool": Counter(row["outcome_proposal"] for row in ordered)}
    Path("reports/v9-reasoning-review.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
