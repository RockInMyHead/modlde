# Воспроизведение эксперимента

Команды выполняются из каталога `work/windex-legal-v2`. Требуется Apple Silicon, Python 3.12 и локальная база Qwen3‑1.7B. Зафиксированные версии пакетов приведены в `configs/requirements.lock.txt`.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -B -m unittest discover -s tests -q
.venv/bin/python -Bu model/evidence_attention.py \
  ../../outputs/vindex-law-sft/base-mlx-4bit data configs/evidence_attention_mini.json \
  checkpoints/new-run
.venv/bin/python -Bu -m benchmarks.free_quotes \
  ../../outputs/vindex-law-sft/base-mlx-4bit checkpoints/new-run data/test.jsonl \
  configs/evidence_attention_mini.json reports/new-free-quotes.json
```

Для регенерации корпуса используйте `benchmarks/build_evidence.py` с указанием исходной SQLite и исключений `--exclude-provenance ../../outputs/vindex-law-sft/data/provenance.jsonl`. Скрипт создаёт только новый каталог. Тестовые метки читаются модельным экспериментом после выбора контрольной точки.

Экспериментальные веса лежат отдельно. Выставление экспериментального API и переключение рабочего чата принадлежат этапу после подтверждения качества на новой базовой модели.

Отдельные проверки сохранённой точки.

```bash
.venv/bin/python -Bu -m benchmarks.verify_grounding \
  ../../outputs/vindex-law-sft/base-mlx-4bit checkpoints/evidence-attention-01 \
  data configs/evidence_attention_mini.json reports/new-grounding.json
.venv/bin/python -Bu -m model.verify_evidence \
  ../../outputs/vindex-law-sft/base-mlx-4bit checkpoints/evidence-attention-01 \
  configs/evidence_attention_mini.json источник.txt вариант-А.txt вариант-Б.txt
```

Команда сверки возвращает выбор нейросети и проверенный диапазон цитаты, если выбранный текст найден в представленном источнике.
