"""Optimize a real Qwen3.8-27B attention tail on cached frozen activations."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.tuner.lora import LoRALinear

from model.stream27 import StudioBudget, open_checkpoint, load_tokenizer, log, step, stream_prefix

SYSTEM=("Ты юридический помощник. Ответь по-русски и опирайся на предоставленный текст. "
        "Сохрани точность цитат. Укажи, если источника недостаточно для запрошенного вывода.")


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def prompt_tokens(tokenizer, row):
    body="Выдержка из исторической публикации:\n"+row["context"]+"\n\n"+row["question"]
    rendered=tokenizer.apply_chat_template(
        [{"role":"system","content":SYSTEM},{"role":"user","content":body}],
        tokenize=False,add_generation_prompt=True,enable_thinking=False,
    )
    return tokenizer.encode(rendered,add_special_tokens=False)


def case_tokens(tokenizer, rows, limit):
    inputs=[]
    for arm, cases in rows.items():
        for row in cases:
            prompt=prompt_tokens(tokenizer,row)
            for label,response in ((1,row["target"]),(0,row["foil"])):
                labels=tokenizer.encode(response,add_special_tokens=False)+[tokenizer.eos_token_id]
                tokens=[*prompt,*labels[:-1]]
                if len(tokens)>limit:
                    raise ValueError(f"{row['id']} needs {len(tokens)} tokens")
                inputs.append(dict(id=row["id"],category=row["category"],arm=arm,label=label,
                                   tokens=tokens,first=len(prompt)-1,labels=labels))
    return inputs


def attach(block,settings):
    for name in ("q_proj","v_proj"):
        attention=block.self_attn
        setattr(attention,name,LoRALinear.from_base(
            getattr(attention,name),r=settings["rank"],scale=settings["scale"],dropout=settings["dropout"]))
    return block


def snapshot(block):
    items={key:mx.array(value) for key,value in tree_flatten(block.trainable_parameters())}
    mx.eval(items)
    return items


def feature_projection(norm,h,row):
    return norm(h[:,row["first"]:]).squeeze(0)


def objective(head,norm,h,row):
    values=feature_projection(norm,h,row)
    labels=mx.array(row["labels"])
    return nn.losses.cross_entropy(head(values).astype(mx.float32),labels,reduction="mean")


def evaluate(block,head,norm,items,guard,phase):
    block.eval()
    out=[]
    for index,(row,states) in enumerate(items):
        h=step(block,states)
        loss=objective(head,norm,h,row)
        feature=norm(h[:,-1]).squeeze(0).astype(mx.float32)
        mx.eval(loss,feature)
        out.append(dict(id=row["id"],label=row["label"],category=row["category"],loss=loss.item(),feature=feature))
        if index%8==0:
            guard.check(phase)
    return out


def statistics(rows):
    by_id={}
    for entry in rows:
        by_id.setdefault(entry["id"],{})[entry["label"]]=entry["loss"]
    counts=[values[1]<values[0] for values in by_id.values()]
    return {"pairs":len(counts),"preferred_true":sum(counts),"rate":sum(counts)/len(counts),
            "mean_gold_nll":sum(v[1] for v in by_id.values())/len(counts),
            "mean_foil_nll":sum(v[0] for v in by_id.values())/len(counts)}


class LegalEvidenceHead(nn.Module):
    """Binary learned evidence label on top of the original 27B hidden state."""
    def __init__(self,width,bottleneck=32):
        super().__init__()
        self.down=nn.Linear(width,bottleneck)
        self.out=nn.Linear(bottleneck,1)

    def __call__(self,states):
        normal=states*mx.rsqrt(mx.mean(states**2,axis=-1,keepdims=True)+1e-6)
        return self.out(nn.gelu(self.down(normal))).squeeze(-1)


def train_evidence_head(train,dev,test,output,guard):
    arrays={name:(mx.stack([r["feature"] for r in rows]),mx.array([r["label"] for r in rows],dtype=mx.float32))
            for name,rows in (("train",train),("dev",dev),("test",test))}
    model=LegalEvidenceHead(arrays["train"][0].shape[-1])
    optim_head=optim.AdamW(learning_rate=1e-3)

    def loss(model,x,y):
        logits=model(x)
        return nn.losses.binary_cross_entropy(logits,y,with_logits=True)

    def score(model,x,y):
        logits=model(x)
        errors=mx.abs((logits>=0).astype(mx.float32)-y)
        mx.eval(errors)
        return int(y.size-errors.sum().item())

    baseline=score(model,*arrays["test"])
    gradients=nn.value_and_grad(model,loss)
    best=(float("inf"),{})
    for i in range(100):
        value,g=gradients(model,*arrays["train"])
        optim_head.update(model,g)
        mx.eval(model.parameters(),optim_head.state,value)
        if (i+1)%10==0:
            dev_loss=loss(model,*arrays["dev"]).item()
            guard.check("evidence_head")
            if dev_loss<best[0]:
                best=(dev_loss,snapshot(model))
    model.update(tree_unflatten(list(best[1].items())))
    path=output/"legal-evidence-head.safetensors"
    mx.save_safetensors(str(path),best[1])
    reloaded=LegalEvidenceHead(arrays["train"][0].shape[-1])
    reloaded.load_weights(str(path))
    ideal=model(arrays["test"][0])
    actual=reloaded(arrays["test"][0])
    assert mx.allclose(ideal,actual,atol=1e-6,rtol=1e-6).item()
    return dict(trainable_parameters=sum(t.size for t in best[1].values()),saved_and_reloaded=True,
                examples=arrays["test"][1].size,random_initial_correct=baseline,
                trained_correct=score(reloaded,*arrays["test"]),
                best_dev_loss=best[0],sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main(args):
    started=monotonic()
    settings=json.loads(args.config.read_text())
    guard=StudioBudget(settings["peak_mib"],settings["max_swap_growth_mib"])
    args.output.mkdir(parents=True,exist_ok=False)
    mx.random.seed(settings["seed"])
    rng=random.Random(settings["seed"])
    c=open_checkpoint(args.model)
    tok=load_tokenizer(c.root,{"trust_remote_code":False})
    cuts={"train":4,"dev":3,"test":3} if args.smoke else {}
    names=("train","dev","test")
    corpus={name:records(args.dataset/(name+".jsonl"))[:cuts.get(name)] for name in names}
    ids=[row["family"] for cases in corpus.values() for row in cases]
    assert len(set(ids))==len(ids)
    inputs=case_tokens(tok,corpus,settings["max_sequence_tokens"])
    if len(inputs)>settings["max_examples_per_run"] or settings["microbatch"]!=1 or settings["adapter_layers"]!=[63]:
        raise ValueError("This host has been budgeted for one real 27B layer and microbatch=1")
    log(phase="setup",cases={name:len(corpus[name]) for name in names},checkpoint=c.manifest(),
        gradient_checkpointing=True,memory=guard.check("setup",health=True))
    streamed=stream_prefix(c,inputs,63,guard)
    split={name:[] for name in names}
    for item,x in zip(inputs,streamed,strict=True):
        split[item["arm"]].append((item,x))
    del streamed
    block=c.block(63)
    norm,head=c.norm_and_head()
    native=objective(head,norm,step(block,split["train"][0][1]),split["train"][0][0]).item()
    attach(block,settings["lora"])
    initial=snapshot(block)
    zero=objective(head,norm,step(block,split["train"][0][1]),split["train"][0][0]).item()
    if abs(native-zero)>1e-5:
        raise RuntimeError(f"Zero adapter altered native suffix NLL: {native}, {zero}")
    params=sum(v.size for v in initial.values())
    if not params or not all(key.endswith((".lora_a",".lora_b")) for key in initial):
        raise RuntimeError("Base weights unexpectedly trainable")
    validation_before=evaluate(block,head,norm,split["dev"],guard,"base_dev")

    def forward(parameters,states):
        block.update(parameters)
        return step(block,states)

    verified_checkpoint=mx.checkpoint(forward)

    def loss(module,states,row):
        output=verified_checkpoint(module.trainable_parameters(),states)
        return objective(head,norm,output,row)

    gradient_fn=nn.value_and_grad(block,loss)
    optimizer=optim.AdamW(learning_rate=settings["learning_rate"],weight_decay=0.01)
    best=(statistics(validation_before)["mean_gold_nll"],0,initial)
    train_pairs=[(r,x) for r,x in split["train"] if r["label"]]
    microsteps=updates=0
    for epoch in range(1,(1 if args.smoke else settings["epochs"])+1):
        block.train()
        order=list(train_pairs)
        rng.shuffle(order)
        for start in range(0,len(order),settings["gradient_accumulation"]):
            batch=order[start:start+settings["gradient_accumulation"]]
            accumulated=None
            values=[]
            for row,states in batch:
                value,gradients=gradient_fn(block,states,row)
                mx.eval(value,gradients)
                values.append(value.item())
                accumulated=gradients if accumulated is None else tree_map(mx.add,accumulated,gradients)
                mx.eval(accumulated)
                microsteps+=1
                guard.check("microbatch")
            gradients=tree_map(lambda v:v/len(batch),accumulated)
            gradients,norm_value=optim.clip_grad_norm(gradients,1.)
            optimizer.update(block,gradients)
            mx.eval(block.trainable_parameters(),optimizer.state,norm_value)
            updates+=1
            if updates==1 or updates%4==0:
                log(phase="update",epoch=epoch,updates=updates,microsteps=microsteps,loss=sum(values)/len(values),
                    gradient_norm=norm_value.item(),memory=guard.check("optimizer",health=True))
        validation=evaluate(block,head,norm,split["dev"],guard,"adapted_dev")
        stats=statistics(validation)
        log(phase="validation",epoch=epoch,**stats)
        if stats["mean_gold_nll"]<best[0] or args.smoke:
            best=(stats["mean_gold_nll"],epoch,snapshot(block))
    if best[1]==0:
        best=(stats["mean_gold_nll"],epoch,snapshot(block))
        selected_on_dev=False
    else:
        selected_on_dev=True
    saved=best[2]
    changed=sum(mx.sum(saved[key]!=old).item() for key,old in initial.items())
    if not changed:
        raise RuntimeError("No adapter values changed")
    path=args.output/"adapters.safetensors"
    # Match the MLX adapter loader's canonical module paths.
    full_prefix="language_model.model.layers.63."
    mx.save_safetensors(str(path),{full_prefix+key:value for key,value in saved.items()})
    (args.output/"adapter_config.json").write_text(json.dumps({
        "fine_tune_type":"lora","num_layers":1,"lora_parameters":settings["lora"]
    },indent=2)+"\n")
    # Open test metrics after the candidate has been selected and saved.
    block.update(tree_unflatten(list(initial.items())))
    reference={part:evaluate(block,head,norm,split[part],guard,"base_"+part) for part in ("train","dev","test")}
    block.update(tree_unflatten(list(saved.items())))
    answer=evaluate(block,head,norm,split["test"],guard,"candidate_test")
    loaded=mx.load(str(path))
    block.update(tree_unflatten([(key.removeprefix(full_prefix),value) for key,value in loaded.items()]))
    after_reload=evaluate(block,head,norm,split["test"],guard,"reload_test")
    assert [r["loss"] for r in answer]==[r["loss"] for r in after_reload]
    independent_head=train_evidence_head(reference["train"],reference["dev"],reference["test"],args.output,guard)
    result=dict(
        actual_base=c.manifest(),zero_adapter_native_nll=native,zero_adapter_nll=zero,
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),saved_and_reloaded=True,
        changed_values=changed,trainable_parameters=params,epochs=epoch,selected_epoch=best[1],dev_selection_improved=selected_on_dev,
        updates=updates,microsteps=microsteps,gradient_accumulation=settings["gradient_accumulation"],
        base_test=statistics(reference["test"]),adapted_test=statistics(answer),
        test_method="full-vocabulary teacher-forced loss and true-vs-foil ranking, not open generation",
        evidence_head=independent_head,trials={name:len(corpus[name]) for name in names},
        seconds=round(monotonic()-started,2),memory=guard.check("finished",health=True),
    )
    (args.output/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    raw={name:[{k:v for k,v in row.items() if k!="feature"} for row in data]
         for name,data in (("base",reference["test"]),("adapted",answer))}
    (args.output/"paired_losses.json").write_text(json.dumps(raw,ensure_ascii=False,indent=2)+"\n")
    log(phase="complete",**result)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for name in ("model","dataset","config","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--smoke",action="store_true")
    main(cli.parse_args())
