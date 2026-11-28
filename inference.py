"""Этап 3: инференс на СЫРОМ тесте.
Запуск: python inference.py --test_path data/interim/test_raw.csv
Рядом с тестом создаёт {stem}_predicts.csv и {stem}_metrics.txt.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from modules.config import RAW_ENCODING, RAW_SEP, ID_COL, TARGET, MODELS_DIR


def main():
    ap = argparse.ArgumentParser(description="Предсказание цены аренды на сыром тесте")
    ap.add_argument("--test_path", required=True, help="путь к сырой тестовой выборке (.csv)")
    ap.add_argument("--model_path", default=str(MODELS_DIR / "best_model.joblib"))
    args = ap.parse_args()

    test_path = Path(args.test_path)
    df = pd.read_csv(test_path, encoding=RAW_ENCODING, sep=RAW_SEP, dtype={ID_COL: str})
    model = joblib.load(args.model_path)          # Pipeline: препроцессинг+модель, обучен на train

    X = df.drop(columns=[TARGET]) if TARGET in df.columns else df
    pred = model.predict(X)                        # сразу в рублях (обратное log-преобразование)

    out = df.copy()
    out["predict"] = pred
    pred_path = test_path.with_name(test_path.stem + "_predicts.csv")
    out.to_csv(pred_path, encoding=RAW_ENCODING, sep=RAW_SEP, index=False)

    y = df[TARGET].values                          # метрики на ВСЁМ тесте
    r2 = r2_score(y, pred)
    mae = mean_absolute_error(y, pred)
    rmse = mean_squared_error(y, pred) ** 0.5
    metrics_path = test_path.with_name(test_path.stem + "_metrics.txt")
    metrics_path.write_text(f"R2={r2:.6f}|MAE={mae:.2f}|RMSE={rmse:.2f}", encoding="utf-8")

    print(f"R2={r2:.4f} | MAE={mae:.1f} | RMSE={rmse:.1f}")
    print("saved:", pred_path.name, "и", metrics_path.name)


if __name__ == "__main__":
    main()