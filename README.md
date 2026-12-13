# Детектор сгенерированных страниц

ЦУ × GigaChat · Бонусный проект по NLP

[Запустить модель в Colab](https://colab.research.google.com/github/mikawoi/nlp-slop-detector/blob/main/predict_colab.ipynb) · [Ноутбук с результатами](NLP_bonus.ipynb) · [Отчёт](REPORT.md) · [Карточка данных](DATA.md) · [Доли по годам](cc_share.csv)

Класс 1 — генерация, пересказ или переписывание нейросетью. Класс 0 — исходный текст. Скор равен 0,6 × прогноз бустинга на признаках стиля + 0,4 × прогноз логистической регрессии на символьном TF-IDF.

## Разметка закрытой выборки

Проверил на Python 3.9.6, macOS arm64. Для чистого окружения подойдёт Python 3.11. Достаточно CPU и 4 ГБ RAM. GPU и CUDA не нужны. После установки разметка работает без сети и внешних API. На 3 000 случайных страницах public (seed 42) запуск занял 8,8 с на CPU. Время зависит от длины документов и процессора.

**1. Получить код и веса.** Если архив уже распакован, сразу перейти в каталог с `predict.py` и выполнить шаг 2.

~~~bash
git clone https://github.com/mikawoi/nlp-slop-detector.git
cd nlp-slop-detector
~~~

[Веса и порог](weights/detector.joblib) входят в репозиторий и архив. Если файл отсутствует, [скачать его отдельно](https://raw.githubusercontent.com/mikawoi/nlp-slop-detector/145233581df8cc437e8ed80b07c1d3d487c3854a/weights/detector.joblib) и сохранить как `weights/detector.joblib`. SHA-256 файла — `fb97e2e222ca5ac84f4134ebedebe5cc5fba1d1d621a33fed4b56176ba3208ec`.

**2. Установить зависимости.** Команды для Linux и macOS.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

**3. Положить входной файл в текущий каталог и запустить одну команду.**

~~~bash
python predict.py --input input.jsonl --output predictions.csv
~~~

Вход — JSONL в UTF-8 со строковыми полями `id` и `text`. Пример есть в [demo.jsonl](demo.jsonl). Используется только текст. Убираю пробельные символы по краям, оставляю первые 10 000 символов. Документы читаются по 64 штуки. Для каждой строки сохраняются исходный ID и порядок. Выход — CSV с заголовком `id,score,pred`. Чем выше скор, тем сильнее модель склоняется к генерации. Метка равна 1 при `score >= 0.41692040224949817`.

В [Colab](https://colab.research.google.com/github/mikawoi/nlp-slop-detector/blob/main/predict_colab.ipynb) можно запустить все ячейки на двух коротких примерах. Для своего файла включить `use_upload` и выбрать один JSONL. Результат скачается как `predictions.csv`. Доступ к Диску и к обучающим текстам не нужен.

## Самопроверка

Для быстрой проверки из клона достаточно первой команды. Остальные команды выполняются из распакованного `NLP_project.zip`. В нём есть файлы организаторов и сохранённые результаты.

~~~bash
python predict.py --input demo.jsonl --output predictions.csv
python predict.py --input sample_input.jsonl --output results/sample.csv
python check.py
python evaluate.py --labels data/public.parquet --predictions results/full.csv
python verify_tables.py
python evaluate.py --labels data/public.parquet --predictions results/oof_blend.csv
~~~

`check.py` переводит весь public в JSONL, дважды запускает разметку и сверяет порядок ID, конечность скоров, метки и допуск 0,001. Дополнительно проверяет пустые строки, Unicode и документы до 650 000 символов.

`results/full.csv` — проверка интерфейса финальной модели на собственном обучении. Для сравнения методов использую отложенные прогнозы в `results/oof.csv`. Скрипт `verify_tables.py` сверяет их с таблицей отчёта через исходный `evaluate.py`, проверяет доли и отдельно сохраняет прогнозы смеси. Для доверительных интервалов он использует группы хостов и похожих страниц. При прямом запуске `evaluate.py` без столбца group_id группы совпадают с ID.

## Результат на public

4 113 страниц, из них 993 генерации. Сгруппировал хосты и близкие дубликаты. В каждом из пяти прогонов три части использовал для обучения, одну для порога, одну для теста. Убрал пробелы по краям, так как перевод строки в конце полностью выдавал класс.

| Модель | PR-AUC | ROC-AUC | F1 | TPR при FPR 1% |
|---|---:|---:|---:|---:|
| Бустинг + TF-IDF | 0,864 | 0,945 | 0,785 | 0,433 |
| Смесь с E5 | 0,849 | 0,941 | 0,782 | 0,391 |
| E5 | 0,640 | 0,853 | 0,612 | 0,138 |
| Qwen, zero-shot | 0,234 | 0,480 | 0,387 | 0,007 |
| Бустинг | 0,834 | 0,934 | 0,757 | 0,353 |
| TF-IDF | 0,822 | 0,927 | 0,748 | 0,347 |

[Все метрики](results/metrics.csv) · [Исключение генератора из обучения](results/logo.csv) · [Срезы](results/slices.csv)

На русском модель ошибочно пометила 154 из 596 человеческих страниц. На английском — 133 из 2 302. По одному срабатыванию делать вывод об авторстве нельзя. Закрытая выборка в оценку не входит.

## Повторить эксперименты

В [основном Colab](https://colab.research.google.com/github/mikawoi/nlp-slop-detector/blob/main/NLP_bonus.ipynb) запустить все ячейки и загрузить архив `NLP_project.zip` в первой ячейке. В нём есть `data/public.parquet`, разбиения групп, собственный [корпус пар](DATA.md) в `data/pairs.parquet` и `data/paired_corpus.parquet`, генерации, эмбеддинги, ответы судьи и снимки данных FineWeb. В открытом репозитории сохранены код, веса, таблицы и графики. Тексты страниц передаются отдельно в архиве.

Локально для повторения всех расчётов на CPU установить зависимости из шага 2 и выполнить из корня распакованного архива следующие команды. Рекомендуется 8 ГБ RAM. Сначала можно проверить комплектность командой `shasum -a 256 -c SHA256SUMS`.

~~~bash
python prepare.py
python train.py
python research.py
python pair_control.py
python shares.py
python verify_tables.py
python check.py
~~~

1. `prepare.py` строит группы и признаки. Разбиение по группам, seed 42.
2. `train.py` обучает модели на публичной выборке, считает отложенные прогнозы и проверку с исключением генераторов. Финальное обучение перезаписывает веса.
3. `research.py` строит пары, проверяет устойчивость и считает срезы. `pair_control.py` повторяет опыт на 48 исходниках с очисткой разметки и выравниванием длины.
4. `shares.py` оценивает доли по годам, языкам и хостам в [cc_share.csv](cc_share.csv). Дополнительно приводит [разбивку по темам](results/cc_topics.csv).

### Сбор с нуля

Для воспроизведения таблиц этот шаг можно пропустить. В [Colab для сбора](https://colab.research.google.com/github/mikawoi/nlp-slop-detector/blob/main/NLP_data.ipynb) выбрать GPU и загрузить `public.parquet` организаторов. Использовал T4, Python 3.13, PyTorch 2.14.1+cu130, Transformers 5.24.1 и huggingface_hub 1.33.0. Нужна сеть и несколько десятков ГБ свободного места для шардов. Скрипт сбора — `collect.py`.

Распаковать содержимое `nlp_cache.zip` в `cache/`, положить `public.parquet` в `data/`, а `sample_input.jsonl` в корень репозитория и выполнить команды выше. Для новой выгрузки состав страниц и ответы моделей могут измениться. Ревизии исходного запуска и ограничения описаны в [карточке данных](DATA.md).
