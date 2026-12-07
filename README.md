# Windex Legal V2

Изолированная экспериментальная ветка `experiment/windex-v2`. Первый эксперимент обучает Attention LoRA для распознавания дословной правовой формулировки среди двух вариантов. Рабочий сервер 27B работает отдельно.

## Эксперимент

1. [Аудит работающей модели](reports/BASELINE_AUDIT.md)
2. [Исследование Qwen4](reports/QWEN4_RESEARCH.md)
3. [Архитектура адаптера и метод оценки](reports/ARCHITECTURE_V2.md)
4. [Происхождение данных](reports/DATASET_AUDIT.md)
5. [Контроль памяти](reports/MEMORY_ANALYSIS.md)
6. [Воспроизведение](reports/DEPLOYMENT_GUIDE.md)
7. [Восстановление](reports/ROLLBACK_GUIDE.md)

Сырые измерения и журналы лежат в `reports/`. Локальные обучающие файлы воспроизводятся скриптом, контрольные точки лежат в `checkpoints/`.

[Итог первой итерации](reports/FINAL_REPORT.md) · [Результаты по сценариям](reports/MODEL_COMPARISON.md)
