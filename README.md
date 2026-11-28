# Lab2. Модель цены аренды квартиры
Гончаренок Андрей, Data Science Camp, лабораторная работа 2.
Регрессия месячной стоимости аренды (`rent_rub`, ₽) по характеристикам объявления.

## Окружение
Python 3.12, менеджер проекта - uv (pyproject.toml + uv.lock).
    uv sync
    uv run jupyter lab
Запускать из корня репозитория (чтобы работал `import modules...`);
в ноутбуках есть bootstrap-ячейка, добавляющая корень в sys.path.
Без uv: python -m venv .venv, активировать, pip install -r requirements.txt.
Точные версии - в uv.lock и requirements.txt.

## Данные
rent_v06.csv + data_description_v06.md положить в data/raw/ (data/ вне git).
12360×26, cp1251, запятая. После 180 дублей и 28 пустых таргетов: 12152.
Сплит (RANDOM_STATE=42): train 7776 / val 1945 / test 2431.
Сырой тест: data/interim/test_raw.csv (cp1251, без обработки).

## Порядок запуска ноутбуков
1. notebooks/01_preparation.ipynb - чтение, сплит, сырой тест, аудит train, журнал.
2. notebooks/02_feature_engineering.ipynb - Pipeline, fit на train, preprocessor.joblib.
3. notebooks/03_modeling.ipynb - сравнение на val, остатки, лучшая модель.

## Инференс
    uv run python inference.py --test_path data/interim/test_raw.csv
Создаёт рядом с тестом test_raw_predicts.csv (тест + predict)
и test_raw_metrics.txt (R2=…|MAE=…|RMSE=…).

## Структура
notebooks/ - ноутбуки 01-03; modules/ - config.py, preprocessing.py;
models/ - preprocessor.joblib, best_model.joblib (Pipeline препроцессинг+модель);
data/raw|interim|processed - данные (вне git);

## Модель и качество
Лучшая по MAE на validation: Ridge + log1p-таргет (TransformedTargetRegressor),
препроцессинг внутри единого Pipeline (принимает сырые признаки).
Validation: MAE≈3446 ₽, R²≈0.855.
Тест (весь): R²=0.8406, MAE=3514.21 ₽, RMSE=5930.04 ₽.
MAE≈16% медианы → подсказка цены, не точная оценка; разрыв val→test ~2% (нет переобучения).

## Использование ИИ-ассистента
ИИ-ассистент использовался для обсуждения решений, написания кода
(структура, пайплайн, оформление, отладка окружения/git). Все ячейки исполнены
и проверены вручную; числа получены исполнением кода; данные проверены независимо
(кодировка, дубли, пропуски, ограничения). Ансамбли/бустинги не использовались.