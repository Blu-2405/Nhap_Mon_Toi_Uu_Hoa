#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Huấn luyện mô hình cuối cùng cho prototype web.

Cấu hình siêu tham số lấy từ kết quả thực nghiệm (results/results.json): chọn lượt chạy có
ROC-AUC CV cao nhất trong 10 lượt (2 phương pháp x 5 seed). Mô hình được huấn luyện trên cùng
tập Train (80%, random_state = 42) đã dùng trong báo cáo, nên chỉ số Test in ra ở cuối có thể
đối chiếu với báo cáo (chênh lệch nhỏ nếu khác phiên bản thư viện).

    python train_model.py --data bank-full.csv
    python train_model.py                      # tự tải dữ liệu từ UCI

Kết quả: models/model.joblib (app.py tự gọi hàm train() nếu chưa có file này).
"""
import argparse
import datetime
import json
import os
import time

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import hpo_xgb_bank as H

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "model.joblib")
RESULTS_PATH = os.path.join(HERE, "results", "results.json")

# nhãn tiếng Việt cho các cột (dùng cho giao diện)
RAW_ORDER = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
             "contact", "day", "month", "campaign", "pdays", "previous", "poutcome"]


def _py(v):
    """Chuyển kiểu numpy sang kiểu Python để lưu/hiển thị JSON."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def pick_best_run(results_path=RESULTS_PATH):
    res = json.load(open(results_path, encoding="utf8"))
    best = max(res["runs"], key=lambda r: r["best_cv_auc"])
    return res, best


def train(data_path=None, out=MODEL_PATH, df=None, verbose=True):
    t0 = time.time()
    res, best = pick_best_run()
    if df is None:
        df = H.load_bank(data_path)
    X, y, num, cat, info = H.prepare(df)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    spw = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))

    pipe = H.build_pipeline(best["best_params"], cat, spw, n_jobs=-1)
    pipe.fit(Xtr, ytr)
    scores = pipe.predict_proba(Xte)[:, 1]
    auc = float(roc_auc_score(yte, scores))

    raw_cols = [c for c in RAW_ORDER if c in X.columns]
    raw_num = [c for c in raw_cols if c in num]
    raw_cat = [c for c in raw_cols if c in cat]

    # vài khách hàng mẫu lấy từ tập Test (có nhãn thật) ở các mức điểm khác nhau
    order = np.argsort(scores)
    picks = [0.995, 0.97, 0.88, 0.60, 0.30, 0.03]
    examples = []
    for q in picks:
        i = int(order[min(len(order) - 1, int(q * len(order)))])
        row = {c: _py(Xte.iloc[i][c]) for c in raw_cols}
        examples.append({"row": row, "score": float(scores[i]), "actual": int(yte[i])})

    bundle = {
        "pipeline": pipe,
        "threshold": float(best["threshold"]),
        "base_rate": float(info["positive_rate"]),
        "raw_cols": raw_cols,
        "columns": list(X.columns),
        "cat_cols": list(cat),
        "categories": {c: sorted(str(v) for v in X[c].unique()) for c in raw_cat},
        "numeric_info": {c: {"min": _py(X[c].min()), "max": _py(X[c].max()),
                             "median": _py(X[c].median())} for c in raw_num},
        "test_scores": scores[order].astype("float32"),
        "test_labels": np.asarray(yte)[order].astype("uint8"),
        "examples": examples,
        "info": {
            "method": best["method"], "seed": best["seed"], "params": best["best_params"],
            "cv_auc": best["best_cv_auc"], "test_auc": auc,
            "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
            "scale_pos_weight": spw,
            "trained_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        },
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    joblib.dump(bundle, out, compress=3)
    if verbose:
        print(f"Đã lưu mô hình: {out}  ({time.time() - t0:.0f} giây)")
        print(f"Cấu hình: {best['method']} seed {best['seed']}  {best['best_params']}")
        print(f"ROC-AUC CV (báo cáo) = {best['best_cv_auc']:.4f} | ROC-AUC Test (vừa huấn luyện) = {auc:.4f} "
              f"| ngưỡng = {bundle['threshold']:.3f}")
    return bundle


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="đường dẫn bank-full.csv (bỏ trống = tự tải)")
    ap.add_argument("--out", default=MODEL_PATH)
    a = ap.parse_args()
    train(a.data, a.out)
