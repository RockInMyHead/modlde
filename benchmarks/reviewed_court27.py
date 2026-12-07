"""Rebuild two adjudicated court benchmarks from the pinned evaluation corpus."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.audit_external27 import read_array


CASES = (
    {
        "id": "court-reviewed-procedure",
        "source_row": "773126da132973d99fb270682d39b9a42ae59b2cda645d34e47ae36f48d66b61",
        "question": (
            "Какого результата добивалась защита, какого извещения не хватало в материалах "
            "и что сделал каждый суд? Раздельно опиши решение районного суда и итог городской жалобы. "
            "Приведи дословный фрагмент о процессуальном нарушении."
        ),
        "criteria": [
            "Защита добивалась прекращения производства.",
            "В деле не хватало сведений об извещении транспортного прокурора.",
            "Районный суд отменил постановление инспектора и направил дело на новое рассмотрение.",
            "Городской суд оставил без изменения решение районного суда, жалобу защитника без удовлетворения.",
        ],
        "verbatim": (
            "в материалах дела отсутствуют сведения об извещении транспортного прокурора о месте и времени рассмотрения дела об административном правонарушении",
            "судья районного суда обоснованно отменил постановление должностного лица и направил дело на новое рассмотрение",
        ),
    },
    {
        "id": "court-reviewed-attribution",
        "source_row": "99a91e6415fc77922be67d41ba5e34a0641339b9f7093254ebe739e02fb664e0",
        "question": (
            "В чём различались позиции заявительницы, Минздравсоцразвития и Минюста, "
            "что решил суд и с какой даты? Дословно процитируй начало резолютивной части с этой датой."
        ),
        "criteria": [
            "Заявительница оспаривала разъяснение, считая его противоречащим Конституции и Трудовому кодексу.",
            "Минздравсоцразвития возражало и считало, что акт не нарушает её права.",
            "Минюст поддержал требование.",
            "Суд признал подпункт «а» пункта 2 недействующим с 23 декабря 2004 года.",
        ],
        "verbatim": ('Признать недействующим с 23 декабря 2004 г. подпункт "а" пункта 2',),
    },
)


def build(source, queue, output):
    queue_rows = [json.loads(line) for line in queue.read_text().splitlines()]
    source_hashes = {step["id"]: step["original_act_sha256"] for task in queue_rows for step in task["steps"]}
    pending = {case["source_row"]: case for case in CASES}
    complete = []
    for row in read_array(source):
        if row["id"] not in pending:
            continue
        case = pending.pop(row["id"])
        text = row["source"]
        digest = sha256(text.encode()).hexdigest()
        if digest != source_hashes[row["id"]]:
            raise ValueError(f"Original act has changed for {case['id']}")
        spans = []
        for quote in case["verbatim"]:
            start = text.index(quote)
            spans.append({"start": start, "end": start + len(quote), "text": quote})
        complete.append({key: value for key, value in case.items() if key != "verbatim"} | {
            "context": text, "source_sha256": digest, "verbatim_spans": spans,
            "review_state": "agent_checked_against_full_act", "scope": "judicial_record_only",
        })
        if not pending:
            break
    if pending:
        raise ValueError(f"Source rows not found: {list(pending)}")
    with output.open("x") as stream:
        for case in sorted(complete, key=lambda row: row["id"]):
            stream.write(json.dumps(case, ensure_ascii=False) + "\n")
    return {"count": len(complete), "sha256": sha256(output.read_bytes()).hexdigest(),
            "review": "agent checked against full acts, no human expert validation or model scoring"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("source", "queue", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    print(json.dumps(build(args.source, args.queue, args.output), ensure_ascii=False, indent=2))
