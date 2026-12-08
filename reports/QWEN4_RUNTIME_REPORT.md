# Нативный запуск Qwen4 на Mac Studio

Проверена текстовая 3-bit сборка MLX-Community с ревизией `4516e87f30a760cf71d80a71b3f36fbdd866242a`. Пять шардов прошли проверку SHA-256, размеров, списка тензоров и непрерывности областей данных. Отключено выполнение внешнего кода токенизатора.

Первый запуск остановлен сторожем памяти внутри стадии загрузки. Следующая попытка выявила ошибку остановки прежней обёртки. В другой попытке остановилась обёртка, а её дочерний Python-процесс продолжил обслуживать порт. Рабочий чат восстановлен с исходной точкой. Контроллер получил проверку владения портом перед принудительным завершением и учитывает фактический рабочий каталог штатного запуска.

[Сборка](https://huggingface.co/mlx-community/Qwen4-35B-A3B-3bit-text) · [Нативная поддержка MLX-LM](https://github.com/ml-explore/mlx-lm/pull/2140)

Повторная сверка без файлового кэширования позволила дойти до RSS 8 743,25 МиБ. Свободная память снова упала до 25%, давление оставалось 1, прирост swap составил 0 МиБ. Сторож прервал загрузку. Нативный Qwen4 не вернул токены, TTFT и пропускная способность не измерены. После прогона чат автоматически вернулся со статусом `ready: true`, пути и хеши совпали.

Установленный Ollama 0.40.21 показывает `qwen4:latest` GGUF Q4_K_M объёмом 36 981 025 380 байт. Установка и список весов не подтверждают пригодность этого варианта для запуска с тем же запасом памяти.

Есть отдельный кандидат oMLX oQ3e с MTP и выгрузкой n-граммной таблицы на SSD. В карточке сборки указано 16,8 ГиБ резидентных весов без KV-cache и рабочих буферов. Другой формат весов и необходимость проверить код нативного токенизатора требуют отдельной квалификации. В стабильной версии oMLX 0.8.5 заявлена поддержка Qwen4 MoE и Lightning MTP. В 0.8.6rc1 добавлен DFlash. Эти режимы на Studio в V8 пока не измерены. [Релизы oMLX](https://github.com/jundot/omlx/releases) · [Сборка с SSD offload](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp)

Воспроизведение на Studio из изолированной копии. Команда с `--approved-snapshot` останавливает чат и требует действующего окна обслуживания. Отчёт и журналы записываются вне production.

```sh
python3 -m scripts.qwen4_window_v5 "$HOME/vindex-studio" > reports/v8/approved.json
python3 -u -m scripts.qwen4_window_v5 "$HOME/vindex-studio" \
  --approved-snapshot reports/v8/approved.json \
  --restore-log reports/v8/restoration.log --timeout 1200 \
  --probe .venv-qwen4/bin/python -Bu -m benchmarks.v4_qwen4 \
  reports/v4-qwen4-checkpoints.json reports/v3-qwen4-tokenizers.json \
  qwen4-3bit-text data-v8/court-pilot.json reports/v8/qwen4.json \
  --probe --max-tokens 512 --v5-trace
curl -fsS http://127.0.0.1:8768/status
```
