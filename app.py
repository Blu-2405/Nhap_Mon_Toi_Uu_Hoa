#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROTOTYPE WEB (chạy trên máy: http://127.0.0.1:5000)

  1) Dự đoán khách hàng: nhập hồ sơ, nhận xác suất đăng ký tiền gửi + lý do chính.
  2) Demo tối ưu siêu tham số TRỰC TIẾP: Random Search và TPE đua nhau trên cùng bài toán.
  3) Kết quả thực nghiệm: số liệu và hình từ báo cáo (results/).

CÁCH CHẠY
    pip install -r requirements.txt
    python app.py --data bank-full.csv        # lần đầu sẽ tự huấn luyện mô hình (khoảng 10 - 60 giây)
    # bỏ --data nếu muốn app tự tải dữ liệu từ UCI (cần Internet)
"""
import argparse
import copy
import json
import os
import threading
import time
import webbrowser

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

import hpo_xgb_bank as H
import train_model as T

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
STATIC_DIR = os.path.join(HERE, "static")

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
CONFIG = {"data": None}
STATE = {"bundle": None, "data": None}
DATA_LOCK = threading.Lock()

HPO_LOCK = threading.Lock()
HPO = {"status": "idle"}
HPO_STOP = threading.Event()


# ----------------------------------------------------------------------------- tiện ích
def get_bundle():
    if STATE["bundle"] is None:
        loaded = joblib.load(T.MODEL_PATH) if os.path.exists(T.MODEL_PATH) else None
        if loaded is not None and "test_labels" in loaded:
            STATE["bundle"] = loaded
        else:
            if loaded is not None:
                print("Mô hình cũ thiếu dữ liệu hiệu chuẩn, đang huấn luyện lại...", flush=True)
            print("Chưa có models/model.joblib, đang huấn luyện (lần đầu)...", flush=True)
            STATE["bundle"] = T.train(CONFIG["data"])
    return STATE["bundle"]


def get_data():
    with DATA_LOCK:
        if STATE["data"] is None:
            df = H.load_bank(CONFIG["data"])
            STATE["data"] = H.prepare(df)
        return STATE["data"]


def validate(payload, b):
    """Kiểm tra và ép kiểu dữ liệu nhập. Trả về (dict hợp lệ, lỗi)."""
    row, errors = {}, []
    for c in b["raw_cols"]:
        v = payload.get(c)
        if v is None or v == "":
            errors.append(f"Thiếu giá trị: {c}")
            continue
        if c in b["categories"]:
            if str(v) not in b["categories"][c]:
                errors.append(f"Giá trị không hợp lệ cho {c}: {v}")
            else:
                row[c] = str(v)
        else:
            try:
                row[c] = float(v)
            except (TypeError, ValueError):
                errors.append(f"{c} phải là số")
    if "age" in row and not (14 <= row["age"] <= 110):
        errors.append("Tuổi phải trong khoảng 14 đến 110")
    if "day" in row and not (1 <= row["day"] <= 31):
        errors.append("Ngày phải từ 1 đến 31")
    if "campaign" in row and row["campaign"] < 1:
        errors.append("Số lần liên hệ trong chiến dịch phải từ 1 trở lên")
    if "previous" in row and row["previous"] < 0:
        errors.append("Số lần liên hệ trước đó không được âm")
    if "pdays" in row and row["pdays"] < -1:
        errors.append("pdays phải là -1 (chưa từng liên hệ) hoặc số ngày không âm")
    return row, errors


def to_frame(row, b):
    r = dict(row)
    r["previously_contacted"] = int(r.get("pdays", -1) != -1)
    return pd.DataFrame([r])[b["columns"]]


def explain(pipe, frame, b, top=6):
    """Đóng góp của từng đặc trưng vào dự đoán (SHAP của XGBoost), gộp các cột one-hot về cột gốc."""
    try:
        import xgboost as xgb
        pre, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
        xt = np.asarray(pre.transform(frame), dtype=float)
        names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
        contrib = clf.get_booster().predict(xgb.DMatrix(xt), pred_contribs=True)[0][:-1]
        cats = sorted(b["cat_cols"], key=len, reverse=True)
        grouped = {}
        for n, v in zip(names, contrib):
            g = next((c for c in cats if n.startswith(c + "_")), n)
            grouped[g] = grouped.get(g, 0.0) + float(v)
        items = sorted(grouped.items(), key=lambda kv: -abs(kv[1]))[:top]
        out = []
        for g, v in items:
            val = frame.iloc[0][g]
            out.append({"feature": g, "value": (val.item() if hasattr(val, "item") else val),
                        "impact": v})
        return out
    except Exception as e:  # không để lỗi giải thích làm hỏng dự đoán
        print("Không tính được giải thích:", e, flush=True)
        return []


# ----------------------------------------------------------------------------- trang và API chính
@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/favicon.ico")
def favicon():
    return "", 204


@app.get("/api/meta")
def api_meta():
    b = get_bundle()
    return jsonify({
        "raw_cols": b["raw_cols"], "categories": b["categories"], "numeric_info": b["numeric_info"],
        "threshold": b["threshold"], "base_rate": b["base_rate"], "info": b["info"],
        "examples": b["examples"],
    })


@app.post("/api/predict")
def api_predict():
    b = get_bundle()
    row, errors = validate(request.get_json(force=True, silent=True) or {}, b)
    if errors:
        return jsonify({"ok": False, "errors": errors}), 400
    frame = to_frame(row, b)
    prob = float(b["pipeline"].predict_proba(frame)[0, 1])
    scores, labels = b["test_scores"], b["test_labels"]
    idx = int(np.searchsorted(scores, prob))
    pct = float(idx / len(scores) * 100)
    # Điểm của mô hình không phải xác suất đã hiệu chuẩn (scale_pos_weight đẩy điểm lên), nên đo tỉ lệ
    # đăng ký THỰC TẾ của các khách trong tập kiểm tra có điểm >= điểm này (tối thiểu 30 khách).
    n_ge = max(30, len(scores) - idx)
    emp = float(labels[len(scores) - n_ge:].mean())
    return jsonify({
        "ok": True, "probability": prob, "threshold": b["threshold"],
        "call": bool(prob >= b["threshold"]), "base_rate": b["base_rate"],
        "lift": emp / b["base_rate"], "percentile": pct,
        "empirical_rate": emp, "empirical_n": n_ge, "test_size": int(len(scores)),
        "factors": explain(b["pipeline"], frame, b),
    })


@app.get("/api/results")
def api_results():
    path = os.path.join(RESULTS_DIR, "results.json")
    if not os.path.exists(path):
        return jsonify({"ok": False, "error": "Không tìm thấy results/results.json"}), 404
    r = json.load(open(path, encoding="utf8"))
    runs = [{k: x[k] for k in ("method", "seed", "best_cv_auc", "test_roc_auc", "test_pr_auc",
                                "optimize_seconds", "latency_ms_per_1000", "best_params")}
            for x in r["runs"]]
    return jsonify({"ok": True, "meta": r["meta"], "data": r["data"], "baseline": r["baseline"],
                    "aggregate": r["aggregate"], "param_importance": r["param_importance"],
                    "top_features": r["top_features"], "runs": runs})


@app.get("/results/<path:name>")
def results_file(name):
    if not name.lower().endswith(".png"):
        return "Not found", 404
    return send_from_directory(RESULTS_DIR, name)


# ----------------------------------------------------------------------------- demo HPO trực tiếp
def hpo_worker(n_trials, n_rows, seed):
    try:
        X, y, num, cat, info = get_data()
        if n_rows < len(X):
            Xs, _, ys, _ = train_test_split(X, y, train_size=n_rows, stratify=y, random_state=seed)
        else:
            Xs, ys = X, y
        spw = float((ys == 0).sum() / max(1, (ys == 1).sum()))
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        def score(params):
            model = H.build_pipeline(params, cat, spw, -1)
            return float(cross_val_score(model, Xs, ys, cv=skf, scoring="roc_auc", n_jobs=1).mean())

        base_params = dict(n_estimators=100, learning_rate=0.3, max_depth=6, subsample=1.0,
                           colsample_bytree=1.0, min_child_weight=1)
        with HPO_LOCK:
            HPO["message"] = "Đang đánh giá cấu hình mặc định..."
        base = score(base_params)
        startup = max(3, min(10, n_trials // 3))
        studies = {
            "random": H.optuna.create_study(direction="maximize", sampler=H.optuna.samplers.RandomSampler(seed=seed)),
            "tpe": H.optuna.create_study(direction="maximize",
                                         sampler=H.optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup)),
        }
        t_start = {"random": 0.0, "tpe": 0.0}
        with HPO_LOCK:
            HPO.update(baseline=base, startup=startup, message="Đang chạy...")
        for i in range(1, n_trials + 1):
            for m in ("random", "tpe"):
                if HPO_STOP.is_set():
                    raise KeyboardInterrupt
                t0 = time.perf_counter()
                trial = studies[m].ask()
                params = H.suggest(trial)
                val = score(params)
                studies[m].tell(trial, val)
                dt = time.perf_counter() - t0
                t_start[m] += dt
                with HPO_LOCK:
                    tr = HPO["trials"][m]
                    best = max(val, tr[-1]["best"]) if tr else val
                    tr.append({"i": i, "value": val, "best": best, "seconds": dt, "params": params})
                    HPO["done"] = i
        with HPO_LOCK:
            HPO["status"] = "done"
            HPO["message"] = "Hoàn tất."
            HPO["summary"] = {m: {"best": studies[m].best_value, "params": studies[m].best_params,
                                  "seconds": t_start[m]} for m in studies}
    except KeyboardInterrupt:
        with HPO_LOCK:
            HPO["status"] = "stopped"
            HPO["message"] = "Đã dừng."
    except Exception as e:
        with HPO_LOCK:
            HPO["status"] = "error"
            HPO["message"] = f"Lỗi: {e}"


@app.post("/api/hpo/start")
def hpo_start():
    p = request.get_json(force=True, silent=True) or {}
    n_trials = int(min(max(int(p.get("n_trials", 15)), 6), 40))
    n_rows = int(min(max(int(p.get("n_rows", 6000)), 2000), 20000))
    seed = int(p.get("seed", 42))
    with HPO_LOCK:
        if HPO.get("status") == "running":
            return jsonify({"ok": False, "error": "Đang có một lượt chạy khác."}), 409
        HPO.clear()
        HPO.update(status="running", n_trials=n_trials, n_rows=n_rows, seed=seed, done=0,
                   trials={"random": [], "tpe": []}, message="Đang khởi động...")
        HPO_STOP.clear()
    threading.Thread(target=hpo_worker, args=(n_trials, n_rows, seed), daemon=True).start()
    return jsonify({"ok": True})


@app.post("/api/hpo/stop")
def hpo_stop():
    HPO_STOP.set()
    return jsonify({"ok": True})


@app.get("/api/hpo/status")
def hpo_status():
    with HPO_LOCK:
        return jsonify(copy.deepcopy(HPO))


# ----------------------------------------------------------------------------- chạy
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="đường dẫn bank-full.csv (bỏ trống = tự tải từ UCI)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    CONFIG["data"] = a.data
    get_bundle()  # nạp (hoặc huấn luyện) mô hình trước khi mở web
    url = f"http://{a.host}:{a.port}"
    print(f"\nPrototype đang chạy tại {url}  (nhấn Ctrl+C để dừng)\n", flush=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=a.host, port=a.port, debug=False, threaded=True)
