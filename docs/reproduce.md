# Как повторить расчёты

[Главная](../README.md) · [Отчёт](report.md) · [Карточка данных](data_card.md)

## Быстрая проверка

Из корня проекта после [установки зависимостей](../README.md#запуск) выполните

```bash
python predict.py --input data/demo.jsonl --output predictions.csv
```

В CSV должно быть две строки данных. В [Colab для разметки](https://colab.research.google.com/github/mikawoi/nlp-slop-detector/blob/main/notebooks/predict_colab.ipynb) достаточно запустить все ячейки. Для собственного JSONL включите `use_upload`. Доступ к Диску не требуется.

Файл весов содержит обе модели и порог. SHA-256 — `fb97e2e222ca5ac84f4134ebedebe5cc5fba1d1d621a33fed4b56176ba3208ec`. Скрипт читает по 64 строки и берёт первые 10 000 символов после удаления пробельных символов по краям.

## Исследование в Colab

Откройте [основной ноутбук](https://colab.research.google.com/github/mikawoi/nlp-slop-detector/blob/main/notebooks/NLP_bonus.ipynb), выберите CPU и запустите все ячейки. В первой ячейке загрузите `NLP_project.zip` целиком. Внутри уже есть результаты генерации, эмбеддинги, оценки судьи и срезы FineWeb. Посмотреть сохранённые результаты можно [без запуска](../notebooks/NLP_bonus.ipynb).

## Проверка архива и метрик

Команды ниже выполняются из папки `nlp-slop-detector` распакованного архива. Проверьте контрольные суммы до перезаписи файлов. В Linux вместо `shasum -a 256` можно использовать `sha256sum`.

```bash
shasum -a 256 -c SHA256SUMS
python -m src.check
python -m src.verify_tables
python src/official/evaluate.py --labels data/official/public.parquet --predictions data/predictions/full.csv
python src/official/evaluate.py --labels data/official/public.parquet --predictions data/predictions/oof_blend.csv
```

Сначала смотрю, что команда вообще выдаёт нужный CSV. Для этого [check.py](../src/check.py) запускает модель на примере организаторов, затем на 3 000 случайных страницах (seed 42) и дважды на всех 4 113 страницах. Скрипт сверяет ID, порядок, конечность оценок, совпадение меток и разницу оценок до 0,001. Отдельно проверяет восемь случаев, включая пустую строку, Unicode и текст из 650 000 символов.

У двух последних команд разные задачи. На `full.csv` проверяю только совместимость с официальным скриптом. Эти страницы финальная модель уже видела. Для цифр из отчёта нужен `oof_blend.csv`.

[verify_tables.py](../src/verify_tables.py) сверяет все строки `cc_share.csv` с сохранёнными прогнозами, проверяет результаты для тем и редактур, заново считает метрики через [официальный скрипт](../src/official/evaluate.py) и сверяет их с таблицами. Для интервалов использует группы хостов и похожих страниц. При вызове скрипта напрямую без `group_id` группой считается ID.

| Файл в `data/predictions/` | Что проверяем |
|---|---|
| `sample.csv` | Формат ответа на примере организаторов |
| `full.csv` | Работу финальной модели на её обучающей выборке |
| `oof.csv` | Качество всех методов на отложенных страницах |
| `oof_blend.csv` | Отложенные прогнозы выбранной смеси |

## Повторное обучение на CPU

Рекомендую 8 ГБ RAM. Эти команды заново записывают веса, прогнозы и таблицы. Для сравнения с исходным запуском сохраните сам ZIP.

```bash
python -m src.prepare
python -m src.train
python -m src.research
python -m src.pair_control
python -m src.controls
python -m src.shares
python -m src.verify_tables
python -m src.check
python -m src.figures
```

| Этап | Код | Результат |
|---|---|---|
| Группы и признаки | [prepare](../src/prepare.py), [split](../src/split.py), [model](../src/model.py) | Пять частей, seed 42 |
| Обучение и пороги | [train](../src/train.py) | [Метрики](../reports/training/metrics.csv) и [проверка новых генераторов](../reports/robustness/logo.csv) |
| Пары и ошибки | [research](../src/research.py), [pair_control](../src/pair_control.py) | [Контроль разметки](../reports/training/pair_control.csv) и [срезы](../reports/robustness/slices.csv) |
| Тема и длина фрагментов | [controls](../src/controls.py) | [Классификатор по теме](../reports/training/topic_control.csv) и [повторный пересказ](../reports/robustness/edit_control.csv) |
| Доли по годам | [shares](../src/shares.py) | [Языки и хосты](../reports/prevalence/cc_share.csv), [темы](../reports/prevalence/cc_topics.csv) |
| Графики | [figures](../src/figures.py) | [Три PNG](../reports/figures/) из агрегированных таблиц. Этот этап доступен и в клоне без архива. |

### Как разделил ранние страницы FineWeb

В [shares.py](../src/shares.py) беру первые восемь шестнадцатеричных цифр SHA-256 хоста и делю полученное число на 10. У хостов первого доступного года остатки 0–3 идут в обучение, 4–6 в оценку ложных срабатываний. Все такие хосты убираю из расчёта доли за все годы. Для оценки полноты беру отложенные генерации из public.

## Повторный сбор данных

Этот этап нужен только для новой выгрузки. В [Colab для сбора](https://colab.research.google.com/github/mikawoi/nlp-slop-detector/blob/main/notebooks/NLP_data.ipynb) выберите GPU и загрузите файл организаторов `public.parquet`. Нужны сеть и несколько десятков ГБ свободного места для шардов. В исходном запуске использовал T4, Python 3.13, PyTorch 2.14.1+cu130, Transformers 5.24.1 и huggingface_hub 1.33.0.

Распакуйте содержимое `nlp_cache.zip` в `data/cache/`. В `data/official/` положите `public.parquet` и `sample_input.jsonl`. Выполните команды повторного обучения. В новой выгрузке состав страниц и ответы моделей могут измениться.

[Код сбора](../src/collect.py) · [Источники и ревизии](data_card.md#ревизии-в-сохранённом-запуске)
