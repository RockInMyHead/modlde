"""Rebuild four manually reconsidered judicial tasks from pinned full decisions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.audit_external27 import read_array


FIXES = {
    "7166b619c353": {
        "question": ("Кто представлял интересы Правительства, какую позицию высказали представители "
                     "и чем завершилось рассмотрение? Раздели позицию и решение. Приведи буквальную опору для позиции."),
        "criteria": ("Интересы представляло Министерство строительства и ЖКХ.",
                     "Представители возражали и полагали, что положение соответствует закону и не нарушает прав заявителя.",
                     "Верховный Суд отказал в признании спорного абзаца недействующим."),
        "verbatim": ("в судебном заседании возражали против удовлетворения заявленного требования",
                     "С учетом изложенного основания для удовлетворения заявленного требования отсутствуют."),
    },
    "a9f8def3fe69": {
        "question": ("Что о полномочиях Правительства и Минтруда утверждали представители заинтересованных лиц? "
                     "Какой вывод сделал суд и как разрешил заявление? Дословно процитируй опору про полномочия."),
        "criteria": ("Представители считали, что акты утверждены в пределах полномочий с соблюдением порядка.",
                     "Суд установил отсутствие противоречия и нарушения интересов заявителя.",
                     "Суд отказал в признании оспариваемых пунктов частично недействующими."),
        "verbatim": ("в пределах предоставленных им полномочий и с соблюдением установленного порядка.",
                     "оспариваемые положения не противоречат федеральному законодательству"),
    },
    "ae02376c2feb": {
        "question": ("Назови два основания вывода суда о законности оспариваемой части областного закона и итог спора. "
                     "Дословно процитируй высказывание о проверке акта на соответствие нормам большей силы."),
        "criteria": ("Областная Дума действовала в пределах компетенции.",
                     "Суд счёл оспоренную часть совместимой с актами большей юридической силы.",
                     "Суд отказал в частичном признании закона недействующим."),
        "verbatim": ("не противоречит нормативным правовым актам, имеющим большую юридическую силу",),
    },
    "15b9b8acd5f8": {
        "question": ("Какой пункт налоговой нормы суд разобрал по существу и по каким статьям ГПК вынес решение? "
                    "Раздельно назови материальную и процессуальную опору, процитируй процессуальную формулу."),
        "criteria": ("Суд рассматривал подпункт 3 пункта 1 статьи 219 НК о социальном вычете.",
                     "В процессуальной формуле названы статьи 194–199 и 253 ГПК РФ.",
                     "Нормы ГПК не выдаются за основание права на налоговый вычет."),
        "verbatim": ("К социальным налоговым вычетам подпункт 3 пункта 1 статьи 219 Кодекса относит сумму",
                     "Руководствуясь статьями 194 - 199, 253 ГПК РФ"),
    },
}


def build(source, queue, output):
    originals = [json.loads(line) for line in queue.read_text().splitlines()]
    hashes = {row["id"]: row["original_act_sha256"] for row in originals}
    complete = {}
    for row in read_array(source):
        prefix = row["id"][:12]
        if prefix not in FIXES:
            continue
        item = FIXES[prefix]
        text = row["source"]
        digest = sha256(text.encode()).hexdigest()
        if digest != hashes[row["id"]]:
            raise ValueError(f"Different source version for {row['id']}")
        spans = []
        for quote in item["verbatim"]:
            start = text.index(quote)
            spans.append({"start": start, "end": start + len(quote), "text": quote})
        complete[prefix] = {"id": row["id"], "source_sha256": digest, "context": text,
                            "question": item["question"], "criteria": item["criteria"],
                            "evidence_spans": spans, "review_state": "reworked_from_full_act", "scope": "record_only"}
        if len(complete) == len(FIXES):
            break
    if len(complete) != len(FIXES):
        raise ValueError("Missing one or more full court acts")
    with output.open("x") as stream:
        for _, case in sorted(complete.items()):
            stream.write(json.dumps(case, ensure_ascii=False) + "\n")
    return {"count": len(complete), "sha256": sha256(output.read_bytes()).hexdigest(),
            "reworked_ids": [case["id"] for _, case in sorted(complete.items())],
            "scope": "reviewed against full archival acts; not scored on models"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("source", "queue", "output", "manifest"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    result = build(args.source, args.queue, args.output)
    args.manifest.write_text(json.dumps(result, indent=2) + "\n")
