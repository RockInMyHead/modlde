"""Append traces only for exact members of the frozen public holdout."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from time import time_ns

HOLDOUT = "8f7842f017484158cce129b96492f37036b50ed964405ab27349b9fae6a39b3a"


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def approved():
    data = Path(os.environ["VINDEX_V9_PUBLIC_CASES"]).read_bytes()
    if digest(data) != HOLDOUT:
        raise ValueError("Unexpected public holdout hash")
    return {(r["question"], digest(r["document"].encode())): r["prefix"] for r in json.loads(data)["cases"]}


def identify(question, document):
    return approved().get((question, digest(document.encode())))


def admit_case(question, document):
    return identify(question, document) is not None


def record(phase, payload, **fields):
    case = payload.get("_v9_public_case")
    if case not in approved().values():
        return
    row = {"phase": phase, "timestamp_ns": time_ns(), "case": case,
           "attempt": 2 if "first_attempt" in payload else 1,
           "question": payload["question"], "document_sha256": digest(payload["document"].encode()), **fields}
    output = Path(os.environ["VINDEX_V9_TRACE"])
    with os.fdopen(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
