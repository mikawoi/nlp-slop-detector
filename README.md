# Детектор сгенерированных веб-страниц

ЦУ × GigaChat · Бонусный проект по NLP

[Запустить в Colab](https://colab.research.google.com/github/mikawoi/nlp-slop-detector/blob/main/notebooks/predict_colab.ipynb) · [Исследование в Colab](https://colab.research.google.com/github/mikawoi/nlp-slop-detector/blob/main/notebooks/NLP_bonus.ipynb) · [Отчёт](docs/report.md) · [Данные](docs/data_card.md) · [Воспроизведение](docs/reproduce.md)

Детектор получает текст страницы и отмечает генерации, включая пересказы и переписывания. Использую бустинг на 83 признаках текста и логистическую регрессию на символьном TF-IDF.

## Результат на public

![Сравнение шести методов по PR-AUC, ROC-AUC и F1](reports/figures/methods.png)

При ограничении на ложные срабатывания в 1% смесь находит **43,3% генераций**. При пороге по F1 она ошибочно помечает 154 из 596 русскоязычных человеческих страниц. По одному срабатыванию судить об авторстве нельзя.

[Все метрики](reports/training/metrics.csv) · [Новые генераторы](reports/robustness/logo.csv) · [Доли по годам и доменам](reports/prevalence/cc_share.csv)

## Запуск

Python 3.11, CPU, 4 ГБ RAM. GPU и CUDA не нужны. После установки зависимостей модель работает локально без сети и внешних API. На 3 000 случайных страницах public запуск занял 8,8 с на CPU (macOS arm64, Python 3.9.6, seed 42).

**1. Скачайте проект.** Если у вас есть `NLP_project.zip`, распакуйте его и откройте каталог `nlp-slop-detector`. Для установки с GitHub выполните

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

Код обучения лежит в [src](src/), [основной ноутбук](notebooks/NLP_bonus.ipynb) и два вспомогательных в [notebooks](notebooks/). Исходные тексты и промежуточные расчёты передаются отдельно в архиве для проверки.
