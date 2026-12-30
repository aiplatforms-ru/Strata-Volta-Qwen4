# Strata Volta | Qwen4-35B-A3B

[English](README.md) · [Замеры](#bench) · [MIT](LICENSE)

Запуск Qwen4-35B-A3B на одной Tesla V100 с 16 ГиБ. У двух сборок общий локальный API в формате OpenAI, лимит 400 000 токенов, KV INT8 с 32 768 позициями на GPU и MTP с окном 4.

| Веса | Программа | Профиль |
|---|---|---|
| GSQ-RCO IQ3_XXS | `qwen-gsq` | 40 слоев, отдельная таблица Engram. Для SC117 добавьте `--dual` |
| Gyro-L Fast | `qwen-gyro` | Групповая обработка TQP6/TQP7 на CUDA, объединение SwiGLU, преобразования Адамара и квантования активаций. Для Gyro Abliterated добавьте `--dual` |

Независимая сборка AI Platforms из исходников. Скрипты загружают конкретные версии Strata, применяют патчи из репозитория и собирают программы на вашем компьютере. Совместимые файлы моделей нужно получить отдельно с соблюдением их лицензий.

## Сборка в Linux

Тестовая система - Ubuntu 24.04 x86_64, GCC 13, CMake 3.28, Python 3.12, CUDA Toolkit 12.9 (sm_70), Tesla V100-SXM2 16 GiB, Xeon E5-2673 v3 (AVX2, 12C/24T), 64 GiB RAM.

Сначала установите драйвер NVIDIA и CUDA Toolkit. Выберите новый каталог без пробелов в пути.

```bash
sudo apt install git build-essential cmake ninja-build binutils python3-venv
git clone https://github.com/aiplatforms-ru/Strata-Volta-Qwen4.git
cd Strata-Volta-Qwen4
export CUDA_HOME=/usr/local/cuda-12.9
python3 scripts/prepare.py
JOBS=4 bash scripts/build.sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r work/src/qwen-api/terminal/requirements.txt
bash scripts/verify.sh
```

Для одного варианта передайте `qwen-gsq` или `qwen-gyro` в prepare.py и build.sh. Для verify.sh укажите имя соответствующей программы. При изменении патчей задайте новый абсолютный путь `WORK` для всех команд и обновите путь к requirements.txt. Для локальных клонов, названных по ключам из revisions.json, используйте `python scripts/prepare.py --offline /path/to/clones`.

## Файлы модели и локальный API

Нужна папка пакета Strata с соответствующим токенизатором в `pack/tokenizer` (словарь, merges, метаданные, типы токенов и шаблон чата). Таблица Engram Q8_0 подключается отдельно. Для MTP укажите каталог, подготовленный из совместимого файла Q8_0 командой ниже. Если слои в GGUF ещё не разделены, проверьте структуру через `tools/qwen4_intake.py` перед применением `tools/qwen4_split_gguf.py`. Готовые trunk40 и noPLE не требуют разделения.

```bash
A="$PWD/models"
python work/src/qwen-api/terminal/tools/mtp_qwen4_rt.py \
  --gguf "$A/mtp-Qwen4-35B-A3B-Q8_0.gguf" --out "$A/mtp/rt"
ulimit -l
```

Для закрепления страниц Engram проверьте лимит memlock процесса в КиБ. В рабочей конфигурации GSQ использовано 8388608, у Gyro 25165824.

Замените примеры путей своими. Запустите одну команду с `--check` для проверки путей и выбора API, затем уберите флаг для старта. Для текста без изображений уберите `--vision` и путь к нему.

```bash
A="$PWD/models"
python scripts/serve.py gsq --check \
  --model "$A/qwen4-gsq-rco-iq3-xxs-trunk40.gguf" \
  --pack "$A/pack" --tokenizer "$A/pack/tokenizer" \
  --engram "$A/engram-Q8_0.gguf" --draft "$A/mtp/rt" \
  --vision "$A/mmproj-Qwen4-35B-A3B-BF16.gguf"

python scripts/serve.py gyro --check \
  --model "$A/Qwen4-35B-A3B-Gyro-L-fast-noPLE.gguf" \
  --pack "$A/pack" --tokenizer "$A/pack/tokenizer" \
  --engram "$A/engram-Q8_0.gguf" --draft "$A/mtp/rt" \
  --draft-vocab "$A/draft_vocab.bin" --vision "$A/mmproj-F16.gguf"
```

По умолчанию температура 1, top_p 0,95 и top_k 20. С `--dual` температура рассуждений 1, ответов и инструментов 0,6. Нужна одна GPU и один слот. Резерв 64 МиБ, у GSQ с двумя температурами 256 МиБ. Изменить его можно через `--reserve`. Для замеренного профиля добавьте `--expert-profile ФАЙЛ` и соответствующий словарь MTP Gyro на 58 963 токена. Без словаря используются настройки движка. Vision работает на 10 потоках CPU.

API работает без авторизации на локальном интерфейсе. Не открывайте порт в сеть. Перед сменой профиля остановите сервер через Ctrl+C. Журналы и настройки хранятся в `work/run/`.

```bash
curl -fsS http://127.0.0.1:8010/v1/models
curl -fsS http://127.0.0.1:8010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-volta","messages":[{"role":"user","content":"Write a Python gcd function."}],"max_tokens":512}'
```

## Тесты API без загрузки модели

Из корня репозитория в активном окружении Python. Проверены 26 тестов формата сообщений и вызовов инструментов.

```bash
(cd work/src/qwen-api/terminal && python -B -m unittest serve.test_frontend)
```

<a id="bench"></a>
## Результаты на тестовой системе

Рассуждения High, ток/с. Один прогрев, по три разных задания в категории, seed 44, лимит 1152 токена на ответ. В категориях указана медиана. Для шести задач суммарное число декодированных токенов разделено на общее время генерации. В режиме Off (seed 42, лимит 512) на шести задачах получено 172,4 и 154,8 ток/с. Измерена генерация на коротких запросах при лимите 400 тысяч. На полностью заполненном контексте результат может отличаться.

| Профиль | Python | Алгоритмы | Все 6 задач | Проза на русском |
|---|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS | 182.6 | 143.8 | 161.7 | 118.2 |
| Gyro-L Fast | 161.2 | 138.9 | 147.2 | 113.4 |

Серия от 24 декабря 2026 года. GSQ на базе 0.1.93, Gyro на базе 0.1.92 с CUDA и словарём MTP. Для обоих окно 4, порог 0,5, температура 1, резерв 64 МиБ. Словарь и резерв менялись вместе. Отдельный вклад каждого не измерен.

Это замеры периода оптимизации. Скорость зависит от запроса, пропускной способности памяти и PCIe, состояния кеша и доли принятых предложений MTP. Проверка сборки подтверждает доступность библиотек, наличие ядер SM70 и импорт API. Она не измеряет скорость и не проверяет совместимость весов.

## Исходники и авторство

- `qwen-gsq` - [Niko1221/Strata @ b931c30634](https://github.com/Niko1221/Strata/tree/b931c30634583e5db46bb8ef95433b13d588c249)
- `qwen-gyro` - [agentionai/Strata @ 2a67c490ba](https://github.com/agentionai/Strata/tree/2a67c490bad01335f871d61d08e96da17dee0757)
- `qwen-api` - [Niko1221/Strata @ ac85058cad](https://github.com/Niko1221/Strata/tree/ac85058cad203cbd5aa2ea726fe2156a162eb0ef)

Условия лицензий и авторство исходных проектов сохранены. См. [LICENSE](LICENSE) и уведомления в загруженных исходниках.
