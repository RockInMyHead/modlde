# Windex Legal V2

Рабочий сервер 27B обслуживает чат отдельно от исследовательских веток.

## V6. Проверка рекуррентной A8

- [Отчёт V6](reports/WINDEX_LEGAL_V6.md)

## V5. Квалификация данных и длинных ответов

- [Отчёт V5](reports/WINDEX_LEGAL_V5.md)
- [Сценарий проверки Qwen4](reports/QWEN4_V5_WINDOW.md)

## V4. Полные ответы и многократное применение внутреннего блока

Ветка `experiment/v4-legal-training` сравнивает обычную LoRA с обучаемыми блоками A5.1 и A8 на одной 27B. Контрольные точки сохранены отдельно от сервиса.

- [Отчёт об обучении и судебной проверке V4](reports/WINDEX_LEGAL_V4.md)
- [Изолированная проверка Qwen4](reports/QWEN4_V4_RUNTIME.md)

## V3. Reasoning Block и потоковый обратный проход

Ветка `experiment/v3-reasoning` содержит внутренний обучаемый residual-блок основной 27B, сравнение с LoRA, потоковые градиенты через DeltaNet и независимый тест расчёта дат.

- [Отчёт V3](reports/WINDEX_LEGAL_V3.md)
- [Изолированный Runtime Qwen4](reports/QWEN4_V3_RUNTIME.md)

## Основная 27B

Ветка `experiment/v2-27b` добавляет послойное QLoRA-дообучение действующей 27B с замороженной базой и самостоятельную обучаемую голову доказательств. Веса и обучающие документы хранятся локально.

- [Обучение, память и результаты 27B](reports/ITERATION_V2_27B.md)
- [Расширенный бенчмарк и проверка эталонов](reports/BENCHMARK_V2_27B.md)
- [Проверка MLX-сборок Qwen4](reports/QWEN4_V2_27B.md)

## Вспомогательная 1.7B

Ветка `experiment/windex-v2` обучает Attention LoRA для распознавания дословной правовой формулировки среди двух вариантов.

1. [Аудит работающей модели](reports/BASELINE_AUDIT.md)
2. [Исследование Qwen4](reports/QWEN4_RESEARCH.md)
3. [Архитектура адаптера и метод оценки](reports/ARCHITECTURE_V2.md)
4. [Происхождение данных](reports/DATASET_AUDIT.md)
5. [Контроль памяти](reports/MEMORY_ANALYSIS.md)
6. [Воспроизведение](reports/DEPLOYMENT_GUIDE.md)
7. [Восстановление](reports/ROLLBACK_GUIDE.md)

Сырые измерения и журналы лежат в `reports/`. Локальные обучающие файлы воспроизводятся скриптом, контрольные точки лежат в `checkpoints/`.

[Итог первой итерации](reports/FINAL_REPORT.md) · [Результаты по сценариям](reports/MODEL_COMPARISON.md)
