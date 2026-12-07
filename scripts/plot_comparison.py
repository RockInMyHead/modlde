"""Generate the comparison chart from measured, completed benchmark files."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("summary",type=Path)
    cli.add_argument("grounding",type=Path)
    cli.add_argument("quotes",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    main=json.loads(args.summary.read_text())
    grounding=json.loads(args.grounding.read_text())["arms"]
    quotes=json.loads(args.quotes.read_text())
    labels=["Выбор цитаты\n300 заданий","Смена источника\n150 групп","Свободная цитата\n12 актов"]
    base=[main["base"]["accuracy"],grounding["base"]["all_four_correct"],
          sum(row["exact_quote"] for row in quotes["base"])/len(quotes["base"])]
    adapted=[main["adapted"]["accuracy"],grounding["adapted"]["all_four_correct"],
             sum(row["exact_quote"] for row in quotes["adapted"])/len(quotes["adapted"])]
    fig,ax=plt.subplots(figsize=(8,4.7),layout="constrained")
    width=.34
    for series,name,shift,color in ((base,"Qwen3‑1.7B",-.5,"#5a7185"),(adapted,"Qwen3‑1.7B + LoRA",.5,"#217b61")):
        bars=ax.bar([i+width*shift for i in range(len(labels))],[x*100 for x in series],width,label=name,color=color)
        ax.bar_label(bars,fmt="%.1f%%",padding=3,fontsize=9)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_ylim(0,112)
    ax.set_ylabel("Доля правильных ответов, %")
    ax.set_title("Проверка адаптера Windex Legal V2",loc="left",weight="bold")
    ax.grid(axis="y",alpha=.22)
    ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper right",frameon=False,ncol=2)
    fig.savefig(args.output,dpi=180)
