"""Publish summary tables only when all checks completed on the frozen adapter."""
import argparse
import csv
import json
from pathlib import Path


def main(args):
    out=args.reports
    trial=json.loads((args.checkpoint/"benchmark.json").read_text())
    ground=json.loads((out/"grounding-01.json").read_text())
    free=json.loads((out/"free-quotes-01.json").read_text())
    latency=json.loads((out/"production-latency.json").read_text())
    filtered={key:value for key,value in ground.items() if key!="predictions"}
    quote_counts={arm:{"exact":sum(row["exact_quote"] for row in rows),
                       "total":len(rows),"foreign_cjk":sum(row["chinese_characters"] for row in rows)}
                  for arm,rows in free.items()}
    content={"attention_lora":trial,"grounding_check":filtered,"free_generation":quote_counts,
             "serving_latency":latency["summary"]}
    (out/"BENCHMARK_RESULTS.json").write_text(json.dumps(content,ensure_ascii=False,indent=2)+"\n")
    with (out/"BENCHMARK_RESULTS.csv").open("w") as stream:
        writer=csv.writer(stream)
        writer.writerow(["metric","unit","base","adapted"])
        writer.writerow(["choice_accuracy","fraction",trial["base"]["accuracy"],trial["adapted"]["accuracy"]])
        writer.writerow(["both_orders_correct","fraction",trial["base"]["both_orders_correct"],trial["adapted"]["both_orders_correct"]])
        writer.writerow(["correct_all_four_source_pairs","fraction",ground["arms"]["base"]["all_four_correct"],ground["arms"]["adapted"]["all_four_correct"]])
        writer.writerow(["free_exact_quotes","count",quote_counts["base"]["exact"],quote_counts["adapted"]["exact"]])
    percent=lambda number: f"{number:.1%}".replace(".",",")
    points=lambda number: f"{100*number:.1f}".replace(".",",")
    base,candidate=trial["base"],trial["adapted"]
    orig,alt=(ground["arms"][key] for key in ("base","adapted"))
    rb,ra=(quote_counts[key] for key in ("base","adapted"))
    lines=[
        "# Сравнение моделей и адаптера", "",
        "| Проверка | База | Attention LoRA |", "|---|---:|---:|",
        f"| Точная цитата среди двух вариантов, 300 заданий | {percent(base['accuracy'])} | {percent(candidate['accuracy'])} |",
        f"| Оба порядка вариантов, 150 семейств | {percent(base['both_orders_correct'])} | {percent(candidate['both_orders_correct'])} |",
        f"| Смена формулировки в источнике, все четыре выбора в 150 группах | {percent(orig['all_four_correct'])} | {percent(alt['all_four_correct'])} |",
        f"| Свободная генерация дословной цитаты, 12 актов | {rb['exact']}/12 | {ra['exact']}/12 |",
        "",
        f"На первичном тесте исправлено {trial['corrections']} ошибок. В {trial['regressions']} случаях исходная модель ответила верно, а адаптер ошибся.",
        f"Парный 95% интервал изменения точности первичного теста по семействам составляет от {points(trial['accuracy_delta_95_ci'][0])} до {points(trial['accuracy_delta_95_ci'][1])} процентных пунктов.",
        f"Правило частотности с обучающей выборки без чтения источника даёт {percent(ground['shortcut_original_accuracy'])} на исходном тесте. Проверка буквального вхождения полной строки остаётся эталоном этой конкретной операции.",
        f"На свободных ответах проверка китайских символов сработала в {rb['foreign_cjk']} исходных и {ra['foreign_cjk']} адаптированных ответах из 12.",
        "",
        "Результат относится к эксперименту на Qwen3‑1.7B. Главные риски переноса — переобучение на форму пары, отсутствие оценок юридических выводов по открытым делам и отдельные регрессии по источникам.",
        "",
        "[Числа и доверительные интервалы](BENCHMARK_RESULTS.json) · [CSV](BENCHMARK_RESULTS.csv)",
    ]
    (out/"MODEL_COMPARISON.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("checkpoint",type=Path)
    cli.add_argument("reports",type=Path)
    main(cli.parse_args())
