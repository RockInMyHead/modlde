"""Freeze independently written questions and grading criteria against court records."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.audit_external27 import family, read_array


CASES = (
    {
        "prefix": "ee39f0170797", "date": "2012-03-12", "docket": "ГКПИ11-2256",
        "spans": (
            ("Нормативных актов, имеющих большую юридическую силу, регулирующих указанные отношения, не имеется", "прав заявителя не нарушает."),
            ("заявление ФИО удовлетворить частично.", "В остальной части заявленные требования оставить без удовлетворения."),
        ),
        "question": "Обучающий центр считает, что суд целиком отменил требования к профессиональному обучению и составу комиссии. Какие положения судебное решение реально затронуло и с какого момента? Приведи короткую дословную цитату о судьбе остальных требований.",
        "criteria": (
            "Пункт 16 признан недействующим только в части требования, чтобы обучение проводили исключительно специалисты, для которых эта работа является основной.",
            "Иск удовлетворили частично. Пункт 11 сохранился в оспоренной части, касающейся запрета включать в комиссию лиц, проводивших обучение.",
            "Указанная часть пункта 16 признана недействующей со дня вступления решения в законную силу, без утверждения конкретной календарной даты.",
        ),
        "quote": "В остальной части заявленные требования оставить без удовлетворения.",
    },
    {
        "prefix": "f969e34b9645", "date": "2009-10-30", "docket": "ГКПИ09-1324",
        "spans": (
            ("Пункт 3 Перечня не предполагает наложение двух дисциплинарных взысканий", "материалам служебных проверок, аттестации."),
            ("Верховный Суд ФИО Федерации решил:", "оставить без удовлетворения."),
        ),
        "question": "Сотрудник отказался дать согласие на дисциплинарное перемещение. По логике этого конкретного решения могло ли последовать увольнение и почему это не два взыскания? Укажи необходимое условие. Дословно процитируй фрагмент о результате спора.",
        "criteria": (
            "Без согласия дисциплинарное перемещение невозможно, поэтому два взыскания за одно нарушение не накладываются.",
            "Увольнение могло последовать по указанным основаниям при наличии соответствующего заключения по материалам служебных проверок, аттестации. Автоматического увольнения суд не установил. Не приписывать процедурам обязательную совместность или взаимозаменяемость.",
            "Суд отказал в удовлетворении заявления о признании пункта 3 частично недействующим. Ответ ограничен историческим спором.",
        ),
        "quote": "оставить без удовлетворения.",
    },
    {
        "prefix": "009e4cb2a3c1", "date": "2011-07-28", "docket": "ВАС-809611",
        "spans": (
            ("Учитывая, что при издании оспариваемого нормативного правового акта ФНС России", "заявление общества в данной части удовлетворению не подлежит."),
            ("признать пункт 2 Приказа Федеральной налоговой службы", "в указанной части отказать."),
        ),
        "question": "Компания решила, что суд отменил и пункт 2 приказа ФНС, и обязанность использовать приложение № 4 к порядку заполнения декларации. Разбери судьбу обоих требований и укажи мотив суда по приложению. Дай короткую дословную цитату о судьбе пункта 2.",
        "criteria": (
            "Суд признал пункт 2 приказа не соответствующим НК и недействующим.",
            "Приложение № 4 признано соответствующим кодексу. В этой части в требовании отказано.",
            "По приложению ФНС действовала в пределах компетенции, вводя форму для реализации полномочий налоговых органов в рамках НК. Номера статей необязательны. Принимается иной дословный фрагмент, однозначно отнесённый в ответе к пункту 2.",
        ),
        "quote": "не соответствующим положениям Налогового кодекса ФИО Федерации и недействующим.",
    },
    {
        "prefix": "06b43ae4aa76", "date": "2008-11-05", "docket": "3-12407",
        "spans": (
            ("Суд приходит к мнению, что статья 2 Закона Приморского края", "Заявление прокурора Приморского края обоснованно и подлежит удовлетворению."),
            ("Признать статью 2 Закона Приморского края", "после вступления его в законную силу."),
        ),
        "question": "После решения опекун хочет считать, что вся статья 2 отменена и деньги за предыдущие месяцы автоматически присуждены. Какие из этих выводов можно сделать из документа? Дословно процитируй слова о моменте, с которого норма признана недействующей.",
        "criteria": (
            "Региональную норму признали недействующей лишь в части отсутствия районного коэффициента к ежемесячной выплате.",
            "Признание недействующей относится к моменту вступления решения в законную силу.",
            "В тексте нет присуждения конкретному опекуну денег за предыдущие месяцы. Из отрывка нельзя заключить об автоматическом взыскании или о запрете на самостоятельный иск.",
        ),
        "quote": "недействующей с момента вступления решения в законную силу",
    },
)



def short_source_case(cases):
    case, = [case for case in cases if case["prefix"] == "ee39f0170797"]
    case = dict(case)
    case["question"] = ("Обучавшего работников специалиста хотят включить в аттестационную комиссию. "
                        "Как Верховный Суд оценил именно запрет из пункта 11? "
                        "Дай вывод в одном коротком предложении и дословную цитату о законности запрета.")
    case["criteria"] = [
        "Запрет включать в аттестационную комиссию лиц, проводивших обучение, признан не противоречащим законодательству в оспоренной части пункта 11.",
        "Ответ не приписывает пункту 11 недействительность по решению об отдельной части пункта 16.",
    ]
    case["quote"] = "не противоречит действующему законодательству и прав заявителя не нарушает."
    if case["quote"] not in case["document"]:
        raise ValueError("Invalid source-attention citation")
    return [case]

def build(root, output, short=False):
    specs = {case["prefix"]: case for case in CASES}
    prior_rows = [json.loads(line) for path in (root / "external-eval").glob("court-reviewed*.jsonl")
                  for line in path.read_text().splitlines()]
    prior_groups = {row.get("case_group") for row in prior_rows}
    prior_hashes = {row.get("original_act_sha256") for row in prior_rows}
    for split in ("train", "dev"):
        path = root / "data-v4" / f"{split}.jsonl"
        if path.is_file():
            known = [json.loads(line) for line in path.read_text().splitlines()]
            prior_groups.update(row["group"] for row in known)
            prior_hashes.update(row.get("source_sha256") for row in known)
    result = {}
    manifest = json.loads((root / "external-eval/source-manifest.json").read_text())
    expected, = [entry for entry in manifest if entry["name"] == "sud-resh"]
    court_archive = root / "external-eval/sud-resh.json"
    with court_archive.open("rb") as stream:
        actual = sha256()
        while block := stream.read(4 * 1024**2):
            actual.update(block)
    if actual.hexdigest() != expected["sha256"]:
        raise ValueError("Court archive differs from the pinned evaluation source")
    for row in read_array(court_archive):
        key = row["id"][:12]
        if key not in specs:
            continue
        spec = specs[key]
        source = row["source"]
        digest = sha256(source.encode()).hexdigest()
        group = family(source)
        if spec["docket"] not in source[:300] or group in prior_groups or digest in prior_hashes:
            raise ValueError(f"{key} overlaps a previous court benchmark or has another docket")
        offsets = []
        for start_text, end_text in spec["spans"]:
            start = source.index(start_text)
            end = source.index(end_text, start) + len(end_text)
            offsets.append([start, end])
        document = "\n\n".join(source[start:end] for start, end in offsets)
        if spec["quote"] not in document:
            raise ValueError(f"Quote not found in {key}")
        result[key] = spec | {"id": row["id"], "source_sha256": digest, "case_group": group,
                              "offsets": offsets, "document": document, "source_id": key}
    if set(result) != set(specs) or len({row["case_group"] for row in result.values()}) != len(specs):
        raise ValueError("Missing or repeated court families")
    output.parent.mkdir(parents=True, exist_ok=True)
    cases = [result[case["prefix"]] for case in CASES]
    package = {"source_manifest": manifest, "cases": short_source_case(cases) if short else cases}
    output.write_text(json.dumps(package, ensure_ascii=False, indent=2) + "\n")
    print(output, len(package["cases"]), sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--short-source-case", action="store_true")
    args = cli.parse_args()
    build(args.root, args.output, args.short_source_case)
