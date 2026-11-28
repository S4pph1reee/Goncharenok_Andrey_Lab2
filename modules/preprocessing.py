"""Предобработка и признаки.

Здесь только ДЕТЕРМИНИРОВАННЫЕ правила (одинаковы для train/val/test):
нормализация справочника районов, чинка ограничений, безсостоятельные признаки.
Всё, что УЧИТСЯ (медианы, категории, масштаб), живёт в sklearn-трансформерах
и обучается только на train через fit пайплайна.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)
from modules.config import ID_COL, DATE_COL, TARGET


def normalize_district(v):
    """Справочник районов: регистр, пробелы, суффиксы, опечатки, латиница."""
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower().replace("ё", "е").replace("c", "с")  # лат. c -> кирил. с
    for suf in [" р-н", " мкр.", " район"]:
        if s.endswith(suf):
            s = s[: -len(suf)]
    s = s.replace("перво-майский", "первомайский")
    fix = {"ж/д": "железнодорожный", "центр.": "центральный", "пром.": "промышленный",
           "зареченский": "заречный", "ленинскийй": "ленинский", "кировскии": "кировский"}
    return fix.get(s, s) or np.nan


def clean_frame(d):
    """Чинка ошибок/ограничений. Без состояния -> одинаково везде."""
    d = d.copy()
    for c in [ID_COL, DATE_COL, TARGET]:
        if c in d:
            d = d.drop(columns=c)
    d["district"] = d["district"].map(normalize_district)
    for c in ["elevator", "appliances", "pets_allowed"]:
        d[c] = d[c].map({"да": 1, "нет": 0})
    d["seller_type"] = d["seller_type"].map({"собственник": 1, "агентство": 0})
    d["floors_total"] = d["floors_total"].replace(0, np.nan)          # 0 этажей = заглушка
    d["ceiling_height"] = d["ceiling_height"].where(d["ceiling_height"] <= 4)  # >4 м = ошибка
    d["living_area"] = d["living_area"].clip(upper=d["total_area"])   # жилая <= общая
    rem = (d["total_area"] - d["living_area"]).clip(lower=0)
    d["kitchen_area"] = d["kitchen_area"].clip(upper=rem)             # кухня <= остаток
    d["floor"] = d["floor"].astype(float).clip(upper=d["floors_total"])  # этаж <= этажность
    return d


def add_features(d):
    """Безсостоятельные признаки: отношения, флаги, логарифмы хвостов."""
    d = d.copy()
    d["house_age"] = 2026 - d["year_built"]
    d["living_ratio"] = d["living_area"] / d["total_area"]
    d["kitchen_ratio"] = d["kitchen_area"] / d["total_area"]
    d["floor_ratio"] = d["floor"] / d["floors_total"]
    d["is_first"] = (d["floor"] == 1).astype(int)
    d["is_last"] = (d["floor"] == d["floors_total"]).astype(int)
    d["area_per_room"] = d["total_area"] / d["rooms"].replace(0, 1)
    d["log_metro"] = np.log1p(d["metro_distance_m"])
    d["log_response"] = np.log1p(d["response_time_hours"])
    return d


NUM = ["house_age", "floors_total", "floor", "rooms", "total_area", "living_area",
       "kitchen_area", "ceiling_height", "distance_to_center_km", "photos_count",
       "owner_rating", "balcony", "living_ratio", "kitchen_ratio", "floor_ratio",
       "is_first", "is_last", "area_per_room", "log_metro", "log_response",
       "elevator", "appliances", "pets_allowed", "seller_type"]
ORD = ["renovation", "furniture", "parking"]
CAT = ["district", "house_type"]
ORD_CATS = [["без ремонта", "косметический", "евроремонт", "дизайнерский"],
            ["нет", "частично", "полностью"],
            ["нет", "открытая", "подземная"]]


def build_preprocessor():
    """Единый объект: сырые признаки -> матрица для модели. fit только на train."""
    num = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", StandardScaler())])
    ordp = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OrdinalEncoder(categories=ORD_CATS, handle_unknown="use_encoded_value",
                               unknown_value=-1))])
    cat = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([("num", num, NUM), ("ord", ordp, ORD), ("cat", cat, CAT)])
    return Pipeline([("clean", FunctionTransformer(clean_frame)),
                     ("features", FunctionTransformer(add_features)),
                     ("prep", prep)])