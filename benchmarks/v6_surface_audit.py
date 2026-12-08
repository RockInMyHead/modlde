"""Fit source-free text baselines on D1 train and measure on its pinned splits."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from benchmarks.v5_verify import relative_group_position


def load(root, split, task, manifest):
    data=(root/f"{split}-{task}.jsonl").read_bytes()
    if sha256(data).hexdigest()!=manifest[split][task]["sha256"]:
        raise ValueError(f"{split} {task} differs from its manifest")
    return [json.loads(line) for line in data.splitlines()]


def text_features(text, field):
    tokens=re.findall(r"[^\W\d_]+|\d+|[^\w\s]",text.casefold())
    counts=Counter(f"{field}:word:{token}" for token in tokens)
    counts.update(f"{field}:two:{a} {b}" for a,b in zip(tokens,tokens[1:]))
    counts.update({f"{field}:length:{len(tokens)//5}":1, f"{field}:digits:{sum(t.isdecimal() for t in tokens)}":1,
                   f"{field}:newlines:{text.count(chr(10))}":1})
    return counts


def s3_options(row):
    question=row["question"]
    dates=[datetime.strptime(value,"%d.%m.%Y") for value in re.findall(r"\b\d{2}\.\d{2}\.\d{4}\b",question)]
    order=tuple(sorted(range(len(dates)),key=dates.__getitem__))
    question_features=text_features(question,"question")
    for label,key in ((1,"chosen"),(0,"rejected")):
        # Source text and the shared literal quote are excluded.
        option=text_features(row[key].split("\n\n",1)[0],"option")
        interaction=Counter({f"date-order:{order}:{token}":count for token,count in option.items()})
        yield question_features+option+interaction,label


def s5_example(row):
    features=text_features(row["question"],"question")+text_features(row["claim"],"claim")
    features[f"group:{relative_group_position(row)}"]=1
    return features,row["label"]


def classifier(examples):
    counts=defaultdict(Counter)
    priors=Counter()
    for features,label in examples:
        counts[label].update(features)
        priors[label]+=1
    vocabulary=set().union(*(set(row) for row in counts.values()))
    smooth={k:math.log(sum(v.values())+len(vocabulary)) for k,v in counts.items()}
    total=sum(priors.values())

    def score(features,label):
        return math.log(priors[label]/total)+sum(
            n*(math.log(counts[label][key]+1)-smooth[label])
            for key,n in features.items() if key in vocabulary)

    return score,priors


def audit(args):
    manifest=json.loads(args.manifest.read_text())
    s3={split:load(args.data,split,"s3",manifest) for split in ("train","dev","test")}
    s5={split:load(args.data,split,"s5",manifest) for split in s3}
    preference,_=classifier(item for row in s3["train"] for item in s3_options(row))
    evidence,priors=classifier(s5_example(row) for row in s5["train"])
    result={"scope":"source-free lexical and formatting baselines, fit on train only",
            "manifest_sha256":sha256(args.manifest.read_bytes()).hexdigest(),"s3":{},"s5":{}}
    for split,pairs in s3.items():
        s3_hits=defaultdict(list)
        preference_ties=0
        for row in pairs:
            (preferred,_),(rejected,_)=s3_options(row)
            a=preference(preferred,1)-preference(preferred,0)
            b=preference(rejected,1)-preference(rejected,0)
            tied=math.isclose(a,b,abs_tol=1e-10)
            preference_ties+=tied
            s3_hits[row["family"]].append(a>b and not tied)
        labels=s5[split]
        evidence_hits=Counter()
        categories=Counter()
        for row in labels:
            features,label=s5_example(row)
            prediction=max(priors,key=lambda candidate:evidence(features,candidate))
            categories[label]+=1
            evidence_hits[label]+=int(prediction==label)
        result["s3"][split]={"rows":len(pairs),"families":len(s3_hits),
                              "row_correct":sum(map(sum,s3_hits.values())),
                              "row_ties":preference_ties,
                              "families_all_correct":sum(map(all,s3_hits.values()))}
        result["s5"][split]={"rows":len(labels),"families":len({row["family"] for row in labels}),
                              "row_correct":sum(evidence_hits.values()),
                              "train_majority_correct":categories[priors.most_common(1)[0][0]],
                              "by_label":{k:[evidence_hits[k],n] for k,n in categories.items()}}
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("data","manifest","report"):
        cli.add_argument(key,type=Path)
    audit(cli.parse_args())
