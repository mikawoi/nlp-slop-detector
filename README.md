# Детектор сгенерированных веб-страниц

ЦУ × GigaChat · Бонусный проект по NLP

[Запустить в Colab](https://colab.research.google.com/github/mikawoi/nlp-slop-detector/blob/main/notebooks/predict_colab.ipynb) · [Исследование в Colab](https://colab.research.google.com/github/mikawoi/nlp-slop-detector/blob/main/notebooks/NLP_bonus.ipynb) · [Отчёт](docs/report.md) · [Данные](docs/data_card.md) · [Воспроизведение](docs/reproduce.md)

Задача — по тексту страницы определить, написал её человек или сгенерировала языковая модель. Если модель пересказала или переписала готовую страницу, это тоже генерация.

В public нашёл простую подсказку. Все человеческие тексты заканчиваются переводом строки, а у генераций его нет. Перед обучением и разметкой убрал пробельные символы по краям. Ниже результат без этой подсказки.

## Результат на public

![Сравнение шести методов по PR-AUC, ROC-AUC и F1](reports/figures/methods.png)

Оставил бустинг на 83 признаках текста и логистическую регрессию на символьном TF-IDF. Вместе они нашли **827 из 993 генераций** на отложенных страницах. Если ограничить долю ложных срабатываний одним процентом, детектор найдёт только 43,3% генераций.

[Все метрики](reports/training/metrics.csv) · [Новые генераторы](reports/robustness/logo.csv) · [Доли по годам и доменам](reports/prevalence/cc_share.csv)

## Запуск

Для разметки хватит CPU и 4 ГБ RAM. GPU и CUDA не нужны. Проверял на Python 3.9.6, macOS arm64. Для чистого окружения подойдёт Python 3.11. После установки зависимостей разметка работает без сети и внешних API.

На разметку 3 000 случайных страниц public ушло 10,1 с на CPU (seed 42). Время зависит от длины документов и процессора.

**1. Скачайте проект.** Если есть архив `NLP_project.zip`, распакуйте его и откройте папку `nlp-slop-detector`. Для установки с GitHub выполните две команды.

```bash
git clone https://github.com/mikawoi/nlp-slop-detector.git
cd nlp-slop-detector
```

[Веса и порог](weights/detector.joblib) уже включены. При необходимости [скачайте файл отдельно](https://raw.githubusercontent.com/mikawoi/nlp-slop-detector/145233581df8cc437e8ed80b07c1d3d487c3854a/weights/detector.joblib) в `weights/detector.joblib`.

**2. Установите зависимости** (Linux или macOS).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**3. Положите `input.jsonl` рядом с `predict.py` и запустите разметку.**

```bash
python predict.py --input input.jsonl --output predictions.csv
```

| Файл | Формат |
|---|---|
| Вход | JSONL в UTF-8. В каждой строке поля `id` и `text`, оба строковые. Для пробы подойдёт [data/demo.jsonl](data/demo.jsonl). |
| Выход | CSV с колонками `id,score,pred`. Порядок строк сохраняется. Чем выше `score`, тем вероятнее генерация. При `score >= 0.41692040224949817` метка равна 1. |

## Проверка на данных организаторов

Для разметки своих страниц достаточно клона с весами. Для проверки на исходных данных нужен архив `NLP_project.zip`. В распакованной папке рядом с `predict.py` запустите обе команды.

```bash
python -m src.check
python -m src.verify_tables
```

Первая команда проверяет пример организаторов, время работы и два запуска на всём public. Вторая пересчитывает метрики шести методов через официальный `evaluate.py` и сверяет таблицы. Для измерения качества беру только прогнозы на отложенных страницах.

[Код](src/) · [Три ноутбука](notebooks/) · [Как обучить заново](docs/reproduce.md) · [Корпус пар и запросы к моделям](docs/data_card.md)
