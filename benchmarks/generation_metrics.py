"""Stopping and answer slices shared by the laboratory decoders."""


def repeated(tokens):
    return any(len(tokens) >= size * 3 and
               tokens[-size:] == tokens[-size*2:-size] == tokens[-size*3:-size*2]
               for size in range(2, 33))


def answer_slices(tokenizer, tokens, eos_probability, finish, quote, limits):
    slices = {}
    for cap in limits:
        if len(tokens) >= cap or finish in ("eos", "repetition"):
            text = tokenizer.decode(tokens[:cap])
            slices[str(cap)] = {"text": text, "finish": "length" if len(tokens) >= cap else finish,
                                "exact_quote": quote in text,
                                "last_eos_probability": eos_probability[min(cap, len(eos_probability))-1]}
    return slices
