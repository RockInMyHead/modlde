"""Small matched native V7 pilot on disjoint, source-only D3 contrasts."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_unflatten
from benchmarks.v4_decode import StageReader
from model.prefix_v6 import ShardedPrefix
from model.source_reasoning_v7 import SourceReasoningV7
from model.stream27 import load_tokenizer, open_checkpoint, step
from model.stream_engine import HostBudget, atomic_json
from model.train27 import snapshot
from model.train_v6 import contrasts, load_rows, sft_loss, targets
from model.training_v4 import source_span
from model.v4_prompts import prompt_tokens

VERDICTS = {"SUPPORTED": "Подтверждено.", "CONTRADICTED": "Опровергнуто.",
            "PARTIALLY_SUPPORTED": "Частично подтверждено.", "INSUFFICIENT_EVIDENCE": "Недостаточно сведений."}


def read(split, count, manifest):
    path = Path(f"data-v7/d3-numeric/{split}.jsonl")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != manifest[split]["sha256"]:
        raise ValueError(f"{split} differs from its manifest")
    rows = [json.loads(line) for line in payload.splitlines()]
    groups = sorted({row["comparison_group"] for row in rows})[:count]
    out = []
    for row in rows:
        if row["comparison_group"] not in groups:
            continue
        outcome = row["outcomes"]
        conclusion = VERDICTS[row["label"]]
        if outcome["a"] is None:
            conclusion += " В выдержке отсутствует запрошенная числовая граница."
            quote = None
        else:
            labels = {True: "соответствует пределу", False: "выходит за предел"}
            conclusion += f" Значение А {labels[outcome['a']]}, значение Б {labels[outcome['b']]}."
            quote = row["quote"]
        out.append(row | {"question": row["question"] + "\n" + row["claim"],
                          "answer": conclusion + ("\n\n" + quote if quote else ""), "quote": quote})
    return out


def replay_dataset(tok, fingerprint):
    root = Path("data-v5/strategy-balanced")
    manifest = json.loads(Path("reports/v5-strategy-balanced.json").read_text())
    prefix = [*targets(tok, load_rows(root, manifest, "train", "s2")),
              *targets(tok, load_rows(root, manifest, "dev", "s2")),
              *contrasts(tok, load_rows(root, manifest, "dev", "s3"))]
    rows = [r | {"record_id": r["id"]} for line in Path("data-v4/train.jsonl").read_text().splitlines()
            if (r := json.loads(line))["category"] == "general_replay"]
    prepared = targets(tok, rows)
    if len(prepared) != 6:
        raise ValueError("The fixed replay pilot requires six neutral examples")
    store = ShardedPrefix(Path("checkpoints/v6-d1-s2/prefix"), prefix + prepared, fingerprint)
    return [(r["id"], store.read(len(prefix) + i), r["first"]) for i, r in enumerate(prepared)]


def replay_kl(model, decoder, norm, head, case, donor, span):
    _, x, first = case
    before = step(decoder, x)[0, first:]
    after = step(decoder, model.read(x, model.source(donor, span), first))[0, first:]

    def divergence(reference, adapted):
        p = head(norm(reference)).astype(mx.float32)
        q = head(norm(adapted)).astype(mx.float32)
        p = p - mx.logsumexp(p, axis=-1, keepdims=True)
        q = q - mx.logsumexp(q, axis=-1, keepdims=True)
        return mx.sum(mx.exp(p) * (p - q))

    return sum(mx.checkpoint(divergence)(before[i:i+16], after[i:i+16])
               for i in range(0, before.shape[0], 16)) / before.shape[0]


def run(swap_weight=0., replay=False):
    base_output = Path("checkpoints/v7-d3-pilot")
    suffix = "-replay" if replay else "-swap" if swap_weight else ""
    output = Path(f"checkpoints/v7-d3{suffix}-pilot")
    output.mkdir(parents=True, exist_ok=True)
    guard = HostBudget(output)
    manifest = json.loads(Path("reports/v7-d3-numeric.json").read_text())["splits"]
    train, dev = read("train", 3, manifest), read("dev", 2, manifest)
    rows = train + dev
    checkpoint = open_checkpoint(Path("model-meta"))
    try:
        tok = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
        batch = targets(tok, rows)
        spans = [source_span(tok, r, prompt_tokens(tok, r)) for r in rows]
        choices = [tok.encode(text, add_special_tokens=False)[0] for text in VERDICTS.values()]
        assert len(set(choices)) == len(choices)
        store = ShardedPrefix(base_output / "prefix", batch, checkpoint.fingerprint, width=4)
        store.build(checkpoint, StageReader(checkpoint, Path("checkpoints/v4-full-sft/inference-cache"), 0), guard)
        decoder = checkpoint.block(63)
        norm, head = checkpoint.norm_and_head()
        neutral = replay_dataset(tok, checkpoint.fingerprint) if replay else []
        for fixed in ((True,) if replay else (False, True)):
            mx.random.seed(42)
            model = SourceReasoningV7(checkpoint.args.hidden_size, fixed_input=fixed)
            optimizer = optim.AdamW(learning_rate=3e-4)
            order = list(range(len(train)))
            rng = random.Random(7)
            updates = replay_updates = 0
            for epoch in range(2):
                rng.shuffle(order)
                for i in order:
                    guard.check("v7_d3_update")
                    def forward(x):
                        return step(decoder, model(x, spans[i], batch[i]["first"]))
                    primary = sft_loss(forward, head, norm)
                    states = store.read(i)
                    if swap_weight:
                        choices_of_source = [j for j, r in enumerate(train) if j != i
                                             and r["comparison_group"] == train[i]["comparison_group"]]
                        j = choices_of_source[(i + epoch) % len(choices_of_source)]
                        donor = store.read(j)
                        first = batch[i]["first"]
                        target = mx.array([list(VERDICTS).index(train[j]["label"])])

                        def objective(net, row, hidden):
                            memory = net.source(donor, spans[j])
                            h = step(decoder, net.read(hidden[:, :first + 1], memory, first))[:, -1]
                            logits = head(norm(h))[:, mx.array(choices)].astype(mx.float32)
                            contrast = nn.losses.cross_entropy(logits, target, reduction="sum")
                            return primary(net, row, hidden) + swap_weight * len(row["labels"]) * contrast
                    else:
                        objective = primary
                    _, gradients = nn.value_and_grad(model, objective)(model, batch[i], states)
                    optimizer.update(model, gradients)
                    mx.eval(model.parameters(), optimizer.state)
                    updates += 1
                    if replay and updates % 4 == 0:
                        case = neutral[replay_updates % 4]
                        nuisance = (updates // 4 - 1) % len(train)
                        donor = store.read(nuisance)
                        def regularizer():
                            return replay_kl(model, decoder, norm, head, case, donor, spans[nuisance])
                        value, gradients = nn.value_and_grad(model, regularizer)()
                        optimizer.update(model, gradients)
                        mx.eval(model.parameters(), optimizer.state, value)
                        replay_updates += 1
            tag = "fixed" if fixed else "recurrent"
            weights = output / f"{tag}.safetensors"
            parameters = snapshot(model)
            mx.save_safetensors(str(weights), parameters)
            loaded = mx.load(str(weights))
            assert all(mx.array_equal(value, loaded[key]).item() for key, value in parameters.items())
            predictions = []
            for i, row in enumerate(dev, len(train)):
                first = batch[i]["first"]
                x = store.read(i)[:, :first + 1]
                native = model.source(x, spans[i])
                donor_label = "CONTRADICTED" if row["label"] == "SUPPORTED" else "SUPPORTED"
                donor = next(j for j, r in enumerate(dev, len(train))
                             if r["comparison_group"] == row["comparison_group"] and r["label"] == donor_label)
                def classify(evidence):
                    h = step(decoder, model.read(x, evidence, first))[:, -1]
                    return head(norm(h))[0, mx.array(choices)].astype(mx.float32).tolist()
                predictions.append({"group": row["comparison_group"], "expected": row["label"], "donor": rows[donor]["label"],
                                    "native": classify(native), "off": classify(None),
                                    "swapped": classify(model.source(store.read(donor), spans[donor]))})
            replay_dev = {case[0]: replay_kl(model, decoder, norm, head, case,
                                            store.read(0), spans[0]).item() for case in neutral[4:]}
            comparison = {}
            if replay:
                plain = base_output / "fixed.safetensors"
                receipt = json.loads(Path("reports/v7-d3-fixed.json").read_text())
                if sha256(plain.read_bytes()).hexdigest() != receipt["weight_sha256"]:
                    raise ValueError("The fixed SFT baseline differs from its receipt")
                model.update(tree_unflatten(mx.load(str(plain))))
                comparison = {case[0]: replay_kl(model, decoder, norm, head, case,
                                                 store.read(0), spans[0]).item() for case in neutral[4:]}
            atomic_json(Path(f"reports/v7-d3-{tag}{suffix}.json"),
                        {"scope": "Native D3 SFT pilot and forced first-token classification", "base": checkpoint.fingerprint,
                         "weight_sha256": sha256(weights.read_bytes()).hexdigest(), "updates": 2 * len(train),
                         "tokens": 2 * sum(len(r["labels"]) for r in batch[:len(train)]),
                         "train_groups": sorted({r["comparison_group"] for r in train}),
                         "swap_loss_weight": swap_weight,
                         "replay_updates": replay_updates, "replay_dev_kl": replay_dev,
                         "sft_only_replay_dev_kl": comparison,
                         "logit_order": list(VERDICTS), "predictions": predictions})
    finally:
        checkpoint.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--swap-loss", type=float, choices=(0., .1), default=0.)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.replay and args.swap_loss:
        parser.error("Use separate runs for the replay and source-swap pilots")
    run(args.swap_loss, args.replay)
