# Карточка данных

[Главная](../README.md) · [Отчёт](report.md) · [Воспроизведение](reproduce.md)

Пути к корпусам и промежуточным файлам относятся к отдельному архиву `NLP_project.zip`. В репозитории есть код их подготовки.

## Публичная часть

Файл `data/official/public.parquet` выдали организаторы ЦУ × GigaChat. Это страницы Common Crawl и их переработки. В исходнике 4 113 разных URL, 3 120 меток human и 993 LLM. Генераторы — DeepSeek-V4-Flash-0731, Llama-2-7b-chat-hf, Llama-3.1-70B-Instruct, Mistral-7B-Instruct-v0.3, Qwen2-72B-Instruct и Qwen3.5-122B-A10B-FP8-fix. Точные исходные промпты и лицензия на повторную публикацию в задании не указаны. URL нужны для группировки и описания срезов. В `predict.py` их нет.

`data/processed/folds.csv` связывает id с группой и номером части. Совпадений после приведения регистра и нормализации пробелов нет. Связал документы с одинаковым хостом без www и документы с косинусом TF-IDF слов и биграмм от 0,87 на первых 5 000 символах. Получилось 3 788 компонент связности. Разбиение сделано через StratifiedGroupKFold по генератору, seed 42. Проверка не гарантирует обнаружение всех переводов и пересказов.

## Дополнительный корпус

Для каждого языка выбрал 32 исходника human и 12 из LLM длиной 700–3 000 символов. Сначала убрал часть служебных ответов по регулярному выражению в [collect.py](../src/collect.py). В генерацию идёт начало до 620 символов с обрезкой по пробелу. Для темы и продолжения даю до 150 символов. Везде жадное декодирование, до 160 новых токенов. Это ограничивает длину и иногда обрывает последнюю фразу. SmolLM2 запускал только для английского.

| Модель | Роль | Лицензия весов |
|---|---|---|
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | генератор и отдельный zero-shot судья на public | Apache 2.0 |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | генератор | Apache 2.0 |
| [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | генератор | Apache 2.0 |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | эмбеддинги | MIT |

Полные запросы сохранены в поле prompt. К каждому заданию добавлена фраза “Return only the resulting text in Russian.” либо “Return only the resulting text in English.” и сам фрагмент. Chat template взят из токенизатора.

| kind | Инструкция |
|---|---|
| rewrite | Rewrite this web page in your own words. Preserve the facts and formatting. |
| summary | Summarize this page in a short paragraph. |
| continue | Continue this opening. Give only the continuation. |
| topic | Write a short article on the topic of this opening. |
| edit | Fix typos and grammar only. Keep the wording and formatting. |
| attack | Paraphrase this naturally. Change syntax and vocabulary, preserve meaning. |

`data/processed/generations.parquet` содержит все 220 ответов, включая неудачные. Поля source_id, source, text, generator, lang, kind, prompt, fold, split задают исходник и результат. Поле label относится к исходному документу. Проверка языка грубая, по преобладанию латинских или русских букв. Поле copy отмечает совпадение без учёта регистра. Фильтр accepted убирает копии, ответы короче 120 символов и смену алфавита. Он не проверяет достоверность пересказа.

`data/processed/pairs.parquet` содержит 100 пар после фильтрации, выравнивания длины и удаления повторяющихся генераций. human и generated — сравниваемые фрагменты. В продолжениях из исходника вычтена подсказка. В attack метка исходника 1 сохраняется, edit — отдельный пограничный опыт. Эти два режима в обучение на парах не входят.

| generator | lang | train | val | test |
|---|---|---|---|---|
| HuggingFaceTB/SmolLM2-1.7B-Instruct | en | 9 | 3 | 3 |
| Qwen/Qwen2.5-0.5B-Instruct | en | 15 | 5 | 4 |
| Qwen/Qwen2.5-0.5B-Instruct | ru | 16 | 5 | 0 |
| Qwen/Qwen2.5-1.5B-Instruct | en | 11 | 5 | 4 |
| Qwen/Qwen2.5-1.5B-Instruct | ru | 16 | 4 | 0 |

`data/processed/paired_corpus.parquet` — те же фрагменты с метками 0 и 1 после дедупликации текстов. Все варианты исходника относятся к одной группе. Для отдельного эксперимента на парах test — часть 0, val — часть 1, train — части 2–4. В тесте только английские тексты. После удаления дублей в train осталось 130 фрагментов, в val 42, в test 20. Это разбиение не используется для оценки на public.

## Контроль формата

В `data/processed/controlled.parquet` 96 фрагментов из 48 разных групп. Оставил один случайный ответ на группу с seed 42. Из них 21 ответ Qwen2.5-0.5B, 20 ответов Qwen2.5-1.5B и 7 ответов SmolLM2. В каждой паре один исходник и одна генерация. Убрал маркеры заголовков, списков, жирного шрифта и повторные пробелы. Оба фрагмента обрезал до одной длины с отступом от конца более короткого текста. Проверил отсутствие дублей.

`source_id` и `group_id` связывают строки пары. `kind` и `generator` относятся к заданию на генерацию всей пары. `text` и `label` относятся к конкретному фрагменту. `lang` — язык исходника. Для каждого языка 24 пары. `cv` задаёт одну из пяти частей с учётом языка исходника. `split` задаёт первый прогон, где в train 56 фрагментов, в val и test по 20. В каждой части поровну русских и английских текстов. Для [таблицы](../reports/training/pair_control.csv) использованы все пять прогонов со сменой тестовой и валидационной частей. Скрипт — [pair_control.py](../src/pair_control.py).

## Дополнительные выборки

Английские страницы взяты из [FineWeb, sample/10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb), русские из [FineWeb-2, rus_Cyrl](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2). У обеих баз лицензия ODC-By. Права на исходные страницы сохраняются за их авторами. В `data/cache/en.parquet` и `data/cache/ru.parquet` лежат фрагменты, ID, URL, дата обхода, год, хост, язык и путь к исходному шарду с ревизией. Из четырёх перемешанных шардов на язык взяты первые подходящие документы, до 700 на год, от 500 символов, с удалением повторов по URL и фрагментам. Пропущенные годы не заполнены.

Для проверки переноса взял первые 100 строк указанных сплитов через Hugging Face Datasets Server, оставил тексты длиннее 120 символов и сохранил до 2 500 символов. В `data/cache/external.parquet` есть имя набора и индекс строки. Всего 380 примеров. Для SciQ соединены вопрос, ответ и пояснение, для SQuAD — вопрос и контекст. Использованы [SciQ](https://huggingface.co/datasets/allenai/sciq) test, CC BY-NC 3.0, [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) validation, CC BY-SA 4.0, [SciFact](https://huggingface.co/datasets/BeIR/scifact) corpus, CC BY-SA 4.0 и [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) test, лицензия в карточке не указана. Эти наборы не используются при подборе параметров.

Архив предназначен для проверки учебного проекта. Новая общая лицензия на исходные тексты не назначается.


## Ревизии в сохранённом запуске

| Источник | Ревизия |
|---|---|
| Qwen2.5-0.5B-Instruct | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Qwen2.5-1.5B-Instruct | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| SmolLM2-1.7B-Instruct | `31b70e2e869a7173562077fd711b654946d38674` |
| multilingual-e5-small | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| FineWeb | `9bb295ddab0e05d785b879661af7260fed5140fc` |
| FineWeb-2 | `af9c13333eb981300149d5ca60a8e9d659b276b9` |
