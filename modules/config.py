"""Единая конфигурация проекта: константы, пути, параметры сырого файла."""
from pathlib import Path

# Воспроизводимость: одна константа во всех местах со случайностью
RANDOM_STATE = 42

# Целевая переменная и служебные колонки
TARGET = "rent_rub"
ID_COL = "listing_id"          # строковый id с ведущими нулями, в признаки не берём
DATE_COL = "publication_date"

# Параметры сырого файла (проверены при чтении: UTF-8 падает, cp1251 читается)
RAW_ENCODING = "cp1251"
RAW_SEP = ","
DATE_FORMAT = "%d.%m.%Y %H:%M"

# Пути от корня проекта
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RAW_FILE = RAW_DIR / "rent_v06.csv"