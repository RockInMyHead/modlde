"""Pin all matched arms at one completed epoch independently of later selection."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil


MATCHED_ARMS = ("recurrent", "lora", "additive")


def run(args):
    receipt=args.adapter/"result.json"
    original=json.loads(receipt.read_text())
    source={}
    completed={}
    for arm in MATCHED_ARMS:
        arm_dir=args.adapter/arm
        if args.selected:
            result=original["arms"][arm]
            epochs=result["epochs"]
            if [r["step"] for r in epochs]!=[0,125,250,375]:
                raise ValueError(f"{arm} has not completed all three D1 epochs")
            epoch=result["selected_epoch"]
            if epoch not in (1,2,3) or epochs[epoch]["epoch"]!=epoch:
                raise ValueError(f"{arm} has an invalid dev selection")
            stats=epochs[epoch]
            path=arm_dir/"weights.safetensors"
            expected=result["selected_sha256"]
            completed[arm]=epochs[-1]["step"]
        else:
            epoch=args.epoch
            path=arm_dir/f"epoch-{epoch}.safetensors"
            stats=json.loads(path.with_suffix(".json").read_text())
            expected=stats["weights_sha256"]
        digest=sha256(path.read_bytes()).hexdigest()
        if digest!=expected or stats["epoch"]!=epoch:
            raise ValueError(f"The checkpoint of {arm} differs from its manifest")
        if stats["identity"]!=original["recipe"]|{"arm":arm}:
            raise ValueError(f"An epoch of {arm} belongs to another training recipe")
        source[arm]=(path,stats,digest)
    args.frozen.mkdir(parents=True,exist_ok=False)
    output={"recipe":original["recipe"],"frozen_epoch":args.epoch,"completed_steps":completed,
            "training_receipt_sha256":sha256(receipt.read_bytes()).hexdigest(),"arms":{}}
    for arm,(path,stats,digest) in source.items():
        folder=args.frozen/arm
        folder.mkdir()
        shutil.copyfile(path,folder/"weights.safetensors")
        output["arms"][arm]={"selected_epoch":stats["epoch"],"selected_sha256":digest,"dev":stats["dev"],
                             "trained_target_tokens":stats["trained_target_tokens"],"steps":stats["step"]}
    (args.frozen/"prefix").symlink_to((args.adapter/"prefix").resolve(),target_is_directory=True)
    (args.frozen/"result.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("adapter",type=Path)
    cli.add_argument("frozen",type=Path)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--epoch",type=int,choices=(1,2,3))
    mode.add_argument("--selected",action="store_true")
    run(cli.parse_args())
