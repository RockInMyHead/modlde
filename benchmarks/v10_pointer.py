"""Evaluate source-bound citation selection through the real oMLX endpoint."""
from dataclasses import asdict
import json
import re

from model.citation_pointer_v10 import Pointer, resolve_pointer
from model.citation_v9 import Source


def spans(text, offset, budget=240):
    boundaries = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", text)]
    start = 0
    for end in [*boundaries, len(text)]:
        if start < end and len(text[start:end].strip()) >= 24:
            while start < end and text[start].isspace():
                start += 1
            yield offset + start, offset + min(end, start + budget)
        start = end


def choose(call, row, strategy):
    source = Source(row["prefix"], row["document"])
    context = f"Вопрос: {row['question']}\nЦель: подтвердить процессуальный итог дела."
    if strategy == "offsets":
        start = row["offsets"][-1][0]
        clue = source.text[start:]
        prompt = (f"{context}\nФрагмент начинается в позиции {start}. Выбери диапазон внутри фрагмента. "
                  "Верни только JSON с целыми start и end относительно начала фрагмента.\n"+clue)
    else:
        if strategy == "prepared":
            ranges = row["offsets"]
        else:
            start = row["offsets"][-1][0]
            ranges = list(spans(source.text[start:], start))
            ranges = sorted(ranges, key=lambda span: (not re.search(
                r"удовлетвор|отказ|отмен|оставить|прекрат", source.text[span[0]:span[1]], re.I),
                span[0]))[:10]
        if not ranges:
            raise ValueError("No candidate fragments")
        prompt = f"{context}\nВерни только JSON {{\"choice\": номер}}.\n" + "\n".join(
            f"{i}: {source.text[a:b]}" for i, (a, b) in enumerate(ranges))
    raw = call(prompt)
    body = json.loads(raw.removeprefix("```json").removesuffix("```").strip())
    if strategy == "offsets":
        a, b = body["start"], body["end"]
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(clue):
            raise ValueError("Offset outside provided excerpt")
        a, b = a + start, b + start
    else:
        choice = body["choice"]
        if type(choice) is not int or not 0 <= choice < len(ranges):
            raise ValueError("Invalid range selection")
        a, b = ranges[choice]
    pointer = Pointer(source.id, source.digest, a, b, "procedural_outcome")
    literal = resolve_pointer(pointer, {source.id: source}, {"procedural_outcome"})
    ca = source.text.index(row["quote"])
    cb = ca + len(row["quote"])
    return {"pointer": asdict(pointer), "quote": literal, "verbatim": True,
            "canonical_span_overlap": max(0, min(b, cb)-max(a, ca))/(cb-ca),
            "semantic_relevance": None}
