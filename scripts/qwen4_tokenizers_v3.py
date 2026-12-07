"""Verify pinned Qwen4 tokenizer assets without executing repository code."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

from tokenizers import Tokenizer


FILES_TEXT = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
FILES_MIXED = ("tiktoken.model", "tokenization_qwen4.py", "tokenizer_config.json")
LIMIT = 16 * 1024**2
EXAMPLES = ("Суд удовлетворил требование частично.", "С 1 января 2024 года.",
            'Цитата: «пункт 2» и "пункт 3".', "Укажите дату вступления в силу.\n")


def fetch(model, files, root):
    root.mkdir(parents=True, exist_ok=True)
    observed = {}
    for name in files:
        path = root / name
        url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{name}"
        if not path.exists():
            with urlopen(url, timeout=30) as response:
                body = response.read(LIMIT + 1)
            if len(body) > LIMIT:
                raise ValueError(f"Oversize tokenizer asset: {name}")
            path.write_bytes(body)
        body = path.read_bytes()
        observed[name] = {"size": len(body), "sha256": sha256(body).hexdigest()}
    return observed


def mixed_encoding(target, config):
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    rank = load_tiktoken_bpe(str(target / "tiktoken.model"))
    specials = {tag: config["added_tokens_decoder"].get(str(tag), {}).get("content", f"<|reserved_token_{tag}|>")
                for tag in range(len(rank), 248320)}
    return tiktoken.Encoding(name="pinned-qwen4-vocabulary", pat_str=config["pretokenize_regex"],
                             mergeable_ranks=rank, special_tokens={value: tag for tag, value in specials.items()})


def run(args):
    catalog = json.loads(args.models.read_text())
    verified = {}
    for index, model in enumerate(catalog):
        target = args.scratch / model["repo"].split("/")[-1]
        files = fetch(model, FILES_TEXT if index == 0 else FILES_MIXED, target)
        config = json.loads((target / "tokenizer_config.json").read_text())
        observed = {"rev": model["revision"], "files": files, "auto_map": config.get("auto_map")}
        if index == 0:
            tokenizer = Tokenizer.from_file(str(target / "tokenizer.json"))
            probes = []
            for sentence in EXAMPLES:
                ids = tokenizer.encode(sentence, add_special_tokens=False).ids
                decoded = tokenizer.decode(ids, skip_special_tokens=False)
                if decoded != sentence:
                    raise ValueError("Text tokenizer changed a legal literal")
                probes.append({"input": sentence, "token_ids": ids, "roundtrip_exact": True})
            observed["russian_roundtrip"] = probes
            text_ids = [row["token_ids"] for row in probes]
        else:
            tokenizer = mixed_encoding(target, config)
            tokens = [tokenizer.encode(sentence) for sentence in EXAMPLES]
            replay = [tokenizer.decode(ids) for ids in tokens]
            if replay != list(EXAMPLES):
                raise ValueError("Mixed tokenizer changed a legal literal")
            observed["russian_roundtrip"] = [{"input": sentence, "token_ids": ids, "roundtrip_exact": True}
                                            for sentence, ids in zip(EXAMPLES, tokens, strict=True)]
            observed["same_ids_as_3bit_text"] = tokens == text_ids
        verified[model["repo"]] = observed
    two = list(verified.values())[1:]
    same = {asset: two[0]["files"][asset]["sha256"] == two[1]["files"][asset]["sha256"] for asset in FILES_MIXED}
    print(json.dumps({"bundles": verified, "identical_mixed_assets": same}, ensure_ascii=False))
    args.output.write_text(json.dumps({"bundles": verified, "identical_mixed_assets": same}, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("models", "scratch", "output"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
