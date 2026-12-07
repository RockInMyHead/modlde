"""Common evaluation prompt for native 27B and Qwen4 experiments."""
SYSTEM = (
    "Отвечай по-русски. Сделай вывод по фактам вопроса, объясни, какие условия нормы выполнены и какие нет. "
    "Разделяй позицию участника и вывод суда. Опирайся на предоставленные источники. "
    "Если просят цитату, скопируй точный фрагмент. Если сведений недостаточно, назови недостающий факт."
)


def verdict_first_case(row):
    instruction = ("Начни с короткого вердикта. Затем дай обоснование и, если запрошена, "
                   "одну короткую дословную цитату.")
    return {**row, "question": f"{row['question']}\n{instruction}"}


def render_prompt(tokenizer, row):
    text = row["question"]
    if row["document"]:
        text = f"Выдержка из источника:\n{row['document']}\n\nЗадача: {text}"
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def prompt_tokens(tokenizer, row):
    return tokenizer.encode(render_prompt(tokenizer, row), add_special_tokens=False)
