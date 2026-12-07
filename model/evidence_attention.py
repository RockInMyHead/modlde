"""Train frozen-4-bit Q/V attention adapters to discriminate exact legal evidence."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.qwen3_5 import create_attention_mask, create_ssm_mask
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import load

GIB = 1024**3
EVIDENCE_SYSTEM = ("Сверь два варианта с приложенным текстом правового акта. "
                   "Выбери вариант, который воспроизводит исходную формулировку дословно. "
                   "Ответь одной буквой: А или Б.")


class MemoryBudget:
    def __init__(self, config):
        self.min_free = config["min_memory_free_percent"]
        self.limit = config["max_process_peak_gib"] * GIB
        self.max_swap_growth = config["max_swap_growth_mib"]
        self.initial_swap = self.swap_mib()
        mx.set_memory_limit(self.limit)
        mx.set_cache_limit(96 * 1024**2)
        self.check()

    @staticmethod
    def swap_mib():
        state = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True)
        amount, unit = re.search(r"used\s*=\s*([0-9.]+)([KMG])", state).groups()
        return float(amount) * {"K": 1 / 1024, "M": 1, "G": 1024}[unit]

    def check(self):
        state = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True)
        free = int(re.search(r"free percentage:\s*(\d+)%", state)[1])
        swap = self.swap_mib()
        peak = mx.get_peak_memory()
        if free < self.min_free or peak > self.limit or swap - self.initial_swap > self.max_swap_growth:
            raise RuntimeError(f"Memory guard stopped experiment: free={free}%, swap={swap:.2f} MiB, peak={peak/GIB:.2f} GiB")
        return {"free_percent": free, "swap_mib": swap, "peak_gib": round(peak/GIB, 3)}


def log(**fields):
    print(json.dumps(fields, ensure_ascii=False), flush=True)


def encode_evidence(tokenizer, context, options):
    user=f"Источник:\n{context}\n\nА. {options[0]}\nБ. {options[1]}"
    rendered=tokenizer.apply_chat_template(
        [{"role":"system","content":EVIDENCE_SYSTEM},{"role":"user","content":user}],
        tokenize=False,add_generation_prompt=True,enable_thinking=False,
    )
    return tokenizer.encode(rendered,add_special_tokens=False)


def read_split(directory, kind, tokenizer, max_tokens):
    examples = []
    for line in (directory/(kind+".jsonl")).read_text().splitlines():
        row = json.loads(line)
        tokens=encode_evidence(tokenizer,row["context"],row["options"])
        if len(tokens) > max_tokens:
            raise ValueError(f"{row['document_id']}: {len(tokens)} tokens exceed configured sequence length")
        examples.append((row, tokens))
    return examples


def batches(rows, width, pad):
    for left in range(0, len(rows), width):
        batch = rows[left:left+width]
        length = max(len(ids) for _, ids in batch)
        inputs = mx.array([ids+[pad]*(length-len(ids)) for _, ids in batch])
        last = mx.array([len(ids)-1 for _, ids in batch])
        labels = mx.array([row["label"] for row, _ in batch])
        yield batch, inputs, last, labels


def choices(model, inputs, last, option_ids):
    text = getattr(model,"language_model",model)
    return output_choices(text,text.model(inputs),last,option_ids)


def output_choices(text, states, last, option_ids):
    final = states[mx.arange(states.shape[0]), last]
    logits = text.model.embed_tokens.as_linear(final) if text.args.tie_word_embeddings else text.lm_head(final)
    return logits[:, option_ids].astype(mx.float32)


def run_layers(layers, states):
    attention = create_attention_mask(states,None)
    recurrent = create_ssm_mask(states,None)
    for layer in layers:
        states=layer(states,mask=recurrent if getattr(layer,"is_linear",False) else attention,cache=None)
    return states


def frozen_prefix(model, inputs, split):
    block=getattr(model,"language_model",model).model
    return run_layers(block.layers[:split],block.embed_tokens(inputs))


def adapted_choices(model, prefix, last, option_ids, split):
    text=getattr(model,"language_model",model)
    block=text.model
    states=block.norm(run_layers(block.layers[split:],prefix))
    return output_choices(text,states,last,option_ids)


def snapshot(model):
    weights = [(name, mx.array(tensor)) for name, tensor in tree_flatten(model.trainable_parameters())]
    mx.eval([tensor for _, tensor in weights])
    return weights


def paired_interval(baseline, candidate, seed):
    groups = defaultdict(list)
    for old, new in zip(baseline, candidate, strict=True):
        if (old["document_id"], old["label"]) != (new["document_id"], new["label"]):
            raise ValueError("Unpaired cases")
        groups[old["document_id"]].append(int(new["correct"])-int(old["correct"]))
    improvements = [sum(items)/len(items) for items in groups.values()]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(improvements, k=len(improvements)))/len(improvements) for _ in range(4000))
    return [means[100], means[3899]]


def summarize(rows):
    groups = defaultdict(list)
    categories = defaultdict(list)
    for row in rows:
        groups[row["document_id"]].append(row["correct"])
        categories[row["category"]].append(row["correct"])
    return {
        "tasks": len(rows),
        "accuracy": sum(row["correct"] for row in rows)/len(rows),
        "both_orders_correct": sum(all(group) for group in groups.values())/len(groups),
        "accuracy_by_category": {key: sum(values)/len(values) for key, values in categories.items()},
    }


def evaluate(model, rows, width, pad, option_ids, memory):
    model.eval()
    total_loss = 0.0
    predictions = []
    for step, (batch, inputs, last, labels) in enumerate(batches(rows, width, pad)):
        scores = choices(model, inputs, last, option_ids)
        values = nn.losses.cross_entropy(scores, labels, reduction="sum")
        picks = mx.argmax(scores, axis=-1)
        mx.eval(values, picks)
        total_loss += values.item()
        for (row, _), picked in zip(batch, picks.tolist(), strict=True):
            predictions.append({key: row[key] for key in ("document_id", "label", "category")}
                               | {"predicted": picked, "correct": picked==row["label"]})
        if step % 8 == 0:
            memory.check()
    return total_loss/len(rows), predictions


def main(args):
    config = json.loads(args.config.read_text())
    memory = MemoryBudget(config)
    mx.random.seed(config["seed"])
    rng = random.Random(config["seed"])
    start = monotonic()
    model, tokenizer = load(str(args.model), trust_remote_code=False)
    mx.eval(model.parameters())
    pad = tokenizer.eos_token_id
    option_ids = [tokenizer.encode(option, add_special_tokens=False) for option in ("А", "Б")]
    if any(len(ids) != 1 for ids in option_ids):
        raise ValueError("The answers must be distinct single tokens")
    option_ids = mx.array([ids[0] for ids in option_ids])
    model.freeze()
    linear_to_lora_layers(model, config["layers"], config["lora"])
    initial = snapshot(model)
    if not initial or any(not name.endswith((".lora_a", ".lora_b")) for name, _ in initial):
        raise RuntimeError("Unexpected trainable parameters")
    trained_parameters = sum(array.size for _, array in initial)
    first_adapter_layer=min(int(re.search(r"\.layers\.(\d+)\.",name)[1]) for name,_ in initial)
    log(phase="setup", parameters=trained_parameters, tensors=[name for name, _ in initial],
        frozen_prefix_layers=first_adapter_layer, memory=memory.check(), seconds=round(monotonic()-start,2))
    seq = config["max_sequence_tokens"]
    train = read_split(args.dataset,"train",tokenizer,seq)
    validation = read_split(args.dataset,"validation",tokenizer,seq)
    if args.smoke:
        train,validation=train[:16],validation[:12]
    width = config["batch"]
    optimizer = optim.AdamW(learning_rate=config["learning_rate"], weight_decay=0.01)

    def loss(model, prefix, last, labels):
        scores=adapted_choices(model,prefix,last,option_ids,first_adapter_layer)
        return nn.losses.cross_entropy(scores, labels, reduction="mean")

    grads_fn = nn.value_and_grad(model, loss)
    _, example, last, _ = next(batches(validation,1,pad))
    whole=choices(model,example,last,option_ids)
    split=adapted_choices(model,frozen_prefix(model,example,first_adapter_layer),last,option_ids,first_adapter_layer)
    if not mx.allclose(whole,split,rtol=0.0001,atol=0.0001).item():
        raise RuntimeError("Partitioned forward pass differs from stock MLX")
    baseline_validation, _ = evaluate(model, validation, width, pad, option_ids, memory)
    best = (float("inf"), None, None)
    for epoch in range(1, (1 if args.smoke else config["epochs"])+1):
        model.train()
        order = list(train)
        rng.shuffle(order)
        for step, (_, inputs, last, labels) in enumerate(batches(order,width,pad),1):
            prefix=mx.stop_gradient(frozen_prefix(model,inputs,first_adapter_layer))
            mx.eval(prefix)
            value, grads = grads_fn(model,prefix,last,labels)
            grads, norm = optim.clip_grad_norm(grads, 1.0)
            optimizer.update(model,grads)
            mx.eval(model.trainable_parameters(),optimizer.state,value,norm)
            if step == 1 or step % 10 == 0:
                log(phase="train",epoch=epoch,step=step,loss=round(value.item(),5),
                    grad_norm=round(norm.item(),5),memory=memory.check(),seconds=round(monotonic()-start,2))
        validation_loss, predictions = evaluate(model,validation,width,pad,option_ids,memory)
        log(phase="validation",epoch=epoch,loss=validation_loss,baseline_loss=baseline_validation,metrics=summarize(predictions))
        if validation_loss < best[0]:
            best=(validation_loss,epoch,snapshot(model))
    weights = best[2]
    delta = sum(mx.sum(old != new).item() for (_, old), (_, new) in zip(initial, weights, strict=True))
    if not delta:
        raise RuntimeError("Training did not change adapter weights")
    args.output.mkdir(parents=True,exist_ok=False)
    mx.save_safetensors(str(args.output/"adapters.safetensors"), dict(weights))
    (args.output/"adapter_config.json").write_text(json.dumps({
        "fine_tune_type":"lora","num_layers":config["layers"],"lora_parameters":config["lora"],
    }, indent=2)+"\n")
    log(phase="saved", changed_values=delta, epoch=best[1], memory=memory.check())
    if args.smoke:
        return
    test = read_split(args.dataset,"test",tokenizer,seq)
    model.update(tree_unflatten(initial))
    before_loss, before = evaluate(model,test,width,pad,option_ids,memory)
    model.update(tree_unflatten(weights))
    after_loss, after = evaluate(model,test,width,pad,option_ids,memory)
    interval = paired_interval(before,after,config["seed"])
    result = {
        "base": summarize(before) | {"loss": before_loss},
        "adapted": summarize(after) | {"loss": after_loss},
        "accuracy_delta_95_ci": interval,
        "regressions": sum(a["correct"] and not b["correct"] for a,b in zip(before,after,strict=True)),
        "corrections": sum(not a["correct"] and b["correct"] for a,b in zip(before,after,strict=True)),
        "trainable_parameters": trained_parameters,
        "changed_values": delta,
        "train_tasks": len(train),
        "validation_tasks": len(validation),
        "selected_epoch": best[1],
        "seconds": round(monotonic()-start,2),
        "memory": memory.check(),
        "adapter_sha256": hashlib.sha256((args.output/"adapters.safetensors").read_bytes()).hexdigest(),
    }
    for name,value in (("benchmark.json",result),("paired_results.json",{"base":before,"adapted":after})):
        (args.output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    log(phase="test",**result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model","dataset","config","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--smoke",action="store_true")
    main(cli.parse_args())
