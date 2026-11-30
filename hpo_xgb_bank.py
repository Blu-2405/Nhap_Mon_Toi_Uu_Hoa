#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TỐI ƯU SIÊU THAM SỐ XGBOOST: Random Search vs Bayesian Optimization (TPE/Optuna)
Bài toán : dự đoán khách hàng đăng ký tiền gửi có kỳ hạn (Bank Marketing, UCI #222)

CÀI ĐẶT
    pip install xgboost optuna scikit-learn pandas numpy matplotlib scipy

CÁCH CHẠY
    # 1) Tải bank-full.csv từ https://archive.ics.uci.edu/dataset/222/bank+marketing
    #    (giải nén bank.zip -> bank-full.csv), rồi chạy:
    python hpo_xgb_bank.py --data bank-full.csv

    # 2) Hoặc để script tự tải từ UCI (cần Internet):
    python hpo_xgb_bank.py

    # 3) Chạy thử nhanh (vài phút) để kiểm tra môi trường:
    python hpo_xgb_bank.py --data bank-full.csv --quick

KẾT QUẢ (thư mục results/):
    results.json            <- tổng hợp toàn bộ số liệu
    trials_all.csv          <- toàn bộ các lần thử của mọi lượt chạy
    *.png                   <- các hình (hội tụ, hộp, ROC/PR, ma trận nhầm lẫn, ...)
    runs/                   <- kết quả từng lượt chạy (checkpoint)
Script lưu từng lượt chạy vào results/runs/, nếu bị ngắt có thể chạy lại, lượt đã xong sẽ được bỏ qua.
"""
import argparse
import io
import json
import os
import platform
import sys
import time
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import optuna
import sklearn
import xgboost
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score,
                             recall_score, f1_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

METHODS = {"random": "Random Search", "tpe": "TPE (Bayesian)"}
COLORS = {"random": "#d1495b", "tpe": "#00798c", "default": "#555555"}
CV_SEED = 42          # cố định cách chia fold cho mọi lượt chạy
MODEL_SEED = 42       # cố định random_state của XGBoost cho mọi lượt chạy
EPS_CONVERGE = 0.001  # ngưỡng "đủ gần nghiệm tốt nhất" khi đếm số lần thử


# --------------------------------------------------------------------------
# 1. DỮ LIỆU
# --------------------------------------------------------------------------
def load_bank(path=None):
    if path is None:
        import urllib.request
        import zipfile
        url = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
        print(f"Đang tải dữ liệu từ {url} ...")
        raw = urllib.request.urlopen(url, timeout=120).read()
        outer = zipfile.ZipFile(io.BytesIO(raw))
        inner = zipfile.ZipFile(io.BytesIO(outer.read("bank.zip")))
        return pd.read_csv(inner.open("bank-full.csv"), sep=";")
    return pd.read_csv(path, sep=None, engine="python")


def prepare(df):
    target = "y" if "y" in df.columns else "deposit"
    n_raw_features = df.shape[1] - 1
    df = df.drop(columns=["duration"], errors="ignore")  # chống rò rỉ nhãn
    y = (df[target].astype(str).str.lower() == "yes").astype(int).values
    X = df.drop(columns=[target]).copy()
    X["previously_contacted"] = (X["pdays"] != -1).astype(int)
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    info = dict(n_rows=int(len(X)), n_raw_features=int(n_raw_features),
                n_features_before_encoding=int(X.shape[1]),
                n_numeric=len(num), n_categorical=len(cat),
                positive_rate=float(y.mean()), n_positive=int(y.sum()))
    return X, y, num, cat, info


# --------------------------------------------------------------------------
# 2. MÔ HÌNH, KHÔNG GIAN TÌM KIẾM, HÀM MỤC TIÊU
# --------------------------------------------------------------------------
def suggest(trial):
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 500, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 10),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
    )


def build_pipeline(params, cat, spw, n_jobs):
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)],
        remainder="passthrough")
    clf = XGBClassifier(tree_method="hist", eval_metric="auc",
                        scale_pos_weight=spw, random_state=MODEL_SEED,
                        n_jobs=n_jobs, verbosity=0, **params)
    return Pipeline([("prep", pre), ("clf", clf)])


def best_so_far(values):
    return np.maximum.accumulate(np.asarray(values, dtype=float)).tolist()


# --------------------------------------------------------------------------
# 3. ĐÁNH GIÁ MỘT CẤU HÌNH TRÊN TEST
# --------------------------------------------------------------------------
def evaluate_config(params, ctx):
    """Huấn luyện lại trên toàn bộ Train, chọn ngưỡng trên Train (OOF), đánh giá Test."""
    pipe = build_pipeline(params, ctx["cat"], ctx["spw"], ctx["n_jobs"])
    pipe.fit(ctx["Xtr"], ctx["ytr"])
    p_te = pipe.predict_proba(ctx["Xte"])[:, 1]

    # ngưỡng chọn bằng dự đoán out-of-fold trên Train (không dùng Test)
    oof = cross_val_predict(build_pipeline(params, ctx["cat"], ctx["spw"], ctx["n_jobs"]),
                            ctx["Xtr"], ctx["ytr"], cv=ctx["skf"],
                            method="predict_proba")[:, 1]
    pr, rc, th = precision_recall_curve(ctx["ytr"], oof)
    f1 = 2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12)
    thr = float(th[int(np.argmax(f1))])
    pred = (p_te >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(ctx["yte"], pred, labels=[0, 1]).ravel()

    # độ trễ suy luận: 1 luồng, 1.000 mẫu, min của 5 lần đo
    pipe.set_params(clf__n_jobs=1)
    xs = ctx["Xte"].iloc[:1000]
    pipe.predict_proba(xs)
    lat = min((lambda t0: (pipe.predict_proba(xs), (time.perf_counter() - t0) * 1000)[1])(time.perf_counter())
              for _ in range(5))
    pipe.set_params(clf__n_jobs=ctx["n_jobs"])

    res = dict(
        test_roc_auc=float(roc_auc_score(ctx["yte"], p_te)),
        test_pr_auc=float(average_precision_score(ctx["yte"], p_te)),
        threshold=thr,
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
        precision=float(precision_score(ctx["yte"], pred, zero_division=0)),
        recall=float(recall_score(ctx["yte"], pred, zero_division=0)),
        f1=float(f1_score(ctx["yte"], pred, zero_division=0)),
        latency_ms_per_1000=float(lat),
    )
    return res, pipe, p_te


# --------------------------------------------------------------------------
# 4. CHẠY MỘT PHƯƠNG PHÁP VỚI MỘT SEED
# --------------------------------------------------------------------------
def run_one(method, seed, ctx, n_trials):
    sampler = (optuna.samplers.RandomSampler(seed=seed) if method == "random"
               else optuna.samplers.TPESampler(seed=seed, n_startup_trials=10))
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial):
        params = suggest(trial)
        model = build_pipeline(params, ctx["cat"], ctx["spw"], ctx["n_jobs"])
        return float(cross_val_score(model, ctx["Xtr"], ctx["ytr"], cv=ctx["skf"],
                                     scoring="roc_auc", n_jobs=1).mean())

    def log_cb(st, tr):
        print(f"   [{method:6s} seed={seed}] trial {tr.number + 1:>3}/{n_trials}  "
              f"AUC_CV={tr.value:.4f}  best={st.best_value:.4f}", flush=True)

    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, callbacks=[log_cb])
    opt_time = time.perf_counter() - t0

    values = [t.value for t in study.trials]
    trials = [dict(trial=t.number + 1, value=t.value,
                   seconds=t.duration.total_seconds() if t.duration else None,
                   **t.params) for t in study.trials]
    best = study.best_trial
    res, pipe, p_te = evaluate_config(best.params, ctx)
    out = dict(method=method, seed=seed, n_trials=n_trials,
               best_cv_auc=float(best.value), best_trial_number=best.number + 1,
               best_params=best.params, optimize_seconds=float(opt_time),
               convergence=best_so_far(values), trials=trials, **res)
    return out, study, pipe, p_te


# --------------------------------------------------------------------------
# 5. HÌNH
# --------------------------------------------------------------------------
def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_convergence(runs, baseline_cv, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in METHODS:
        arr = np.array([r["convergence"] for r in runs if r["method"] == m])
        x = np.arange(1, arr.shape[1] + 1)
        mu, sd = arr.mean(0), arr.std(0)
        ax.plot(x, mu, color=COLORS[m], lw=2, label=f"{METHODS[m]} (TB {arr.shape[0]} seed)")
        ax.fill_between(x, mu - sd, mu + sd, color=COLORS[m], alpha=0.18)
    ax.axhline(baseline_cv, color=COLORS["default"], ls="--", lw=1.2, label="XGBoost mặc định")
    ax.axvline(10.5, color="grey", ls=":", lw=1)
    ax.text(10.7, ax.get_ylim()[0], " hết 10 lần thử ngẫu nhiên đầu của TPE", fontsize=8, va="bottom")
    ax.set_xlabel("Số lần thử (cấu hình đã đánh giá)")
    ax.set_ylabel("ROC-AUC CV tốt nhất tính đến thời điểm đó")
    ax.set_title("Đường hội tụ (trung bình ± độ lệch chuẩn qua các seed)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save_fig(fig, out)


def plot_boxplot(runs, baseline_cv, out):
    fig, ax = plt.subplots(figsize=(5, 4))
    data = [[r["best_cv_auc"] for r in runs if r["method"] == m] for m in METHODS]
    ax.boxplot(data, widths=0.5)
    ax.set_xticks([1, 2], list(METHODS.values()))
    for i, m in enumerate(METHODS, start=1):
        ys = data[i - 1]
        ax.scatter(np.random.RandomState(0).normal(i, 0.04, len(ys)), ys, color=COLORS[m], zorder=3)
    ax.axhline(baseline_cv, color=COLORS["default"], ls="--", lw=1.2, label="XGBoost mặc định")
    ax.set_ylabel("ROC-AUC CV tốt nhất")
    ax.set_title("Độ ổn định qua các seed")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save_fig(fig, out)


def plot_confusion(run, out):
    cm = np.array([[run["tn"], run["fp"]], [run["fn"], run["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["Dự đoán: Không", "Dự đoán: Có"])
    ax.set_yticks([0, 1], ["Thực tế: Không", "Thực tế: Có"])
    ax.set_title(f"{METHODS[run['method']]} (ngưỡng {run['threshold']:.2f})", fontsize=10)
    save_fig(fig, out)


def plot_importance(pipe, method, out, top=10):
    names = [n.split("__", 1)[-1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    imp = np.asarray(pipe.named_steps["clf"].feature_importances_)
    idx = np.argsort(imp)[::-1][:top]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.barh([names[i] for i in idx][::-1], imp[idx][::-1], color=COLORS[method])
    ax.set_xlabel("Mức độ quan trọng (gain)")
    ax.set_title(f"Top {top} đặc trưng, {METHODS[method]}", fontsize=10)
    save_fig(fig, out)
    return [dict(feature=names[i], importance=float(imp[i])) for i in idx]


def plot_roc_pr(curves, yte, out):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for key, p in curves.items():
        lab = METHODS.get(key, "XGBoost mặc định")
        fpr, tpr, _ = roc_curve(yte, p)
        pr, rc, _ = precision_recall_curve(yte, p)
        axs[0].plot(fpr, tpr, color=COLORS[key], label=f"{lab} (AUC={roc_auc_score(yte, p):.3f})")
        axs[1].plot(rc, pr, color=COLORS[key], label=f"{lab} (AP={average_precision_score(yte, p):.3f})")
    axs[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    axs[0].set(xlabel="Tỉ lệ dương giả", ylabel="Tỉ lệ dương thật", title="Đường cong ROC (Test)")
    axs[1].axhline(float(np.mean(yte)), color="k", ls=":", lw=0.8)
    axs[1].set(xlabel="Recall", ylabel="Precision", title="Đường cong Precision-Recall (Test)")
    for a in axs:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    save_fig(fig, out)


def plot_param_importance(imp, out):
    items = sorted(imp.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#edae49")
    ax.set_xlabel("Độ quan trọng của siêu tham số (fANOVA)")
    ax.set_title("Độ nhạy siêu tham số (Random Search, seed đầu tiên)", fontsize=10)
    save_fig(fig, out)


# --------------------------------------------------------------------------
# 6. THỐNG KÊ TỔNG HỢP
# --------------------------------------------------------------------------
def aggregate(runs):
    keys = ["best_cv_auc", "test_roc_auc", "test_pr_auc", "optimize_seconds",
            "latency_ms_per_1000", "precision", "recall", "f1", "threshold"]
    agg = {}
    for m in METHODS:
        rs = [r for r in runs if r["method"] == m]
        agg[m] = {k: dict(mean=float(np.mean([r[k] for r in rs])),
                          std=float(np.std([r[k] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                          min=float(np.min([r[k] for r in rs])),
                          max=float(np.max([r[k] for r in rs]))) for k in keys}
    # số lần thử cần để đạt gần nghiệm tốt nhất (cùng seed, hai phương pháp)
    reach = {m: [] for m in METHODS}
    for s in sorted({r["seed"] for r in runs}):
        pair = {r["method"]: r for r in runs if r["seed"] == s}
        target = max(r["best_cv_auc"] for r in pair.values()) - EPS_CONVERGE
        for m, r in pair.items():
            hit = [i + 1 for i, v in enumerate(r["convergence"]) if v >= target]
            reach[m].append(hit[0] if hit else None)
    agg["trials_to_reach"] = {m: dict(per_seed=v,
                                      mean=float(np.mean([x for x in v if x])) if any(v) else None,
                                      n_reached=int(sum(1 for x in v if x)))
                              for m, v in reach.items()}
    # chênh lệch cặp (TPE - Random) + Wilcoxon
    stats = {}
    seeds = sorted({r["seed"] for r in runs})
    for k in ["best_cv_auc", "test_roc_auc", "test_pr_auc", "optimize_seconds", "latency_ms_per_1000"]:
        a = np.array([next(r[k] for r in runs if r["method"] == "tpe" and r["seed"] == s) for s in seeds])
        b = np.array([next(r[k] for r in runs if r["method"] == "random" and r["seed"] == s) for s in seeds])
        d = a - b
        entry = dict(mean_diff=float(d.mean()),
                     std_diff=float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                     tpe_wins=int((d > 0).sum()), n=int(len(d)))
        try:
            from scipy.stats import wilcoxon
            entry["wilcoxon_p"] = float(wilcoxon(a, b).pvalue)
        except Exception:
            entry["wilcoxon_p"] = None
        stats[k] = entry
    agg["paired_tpe_minus_random"] = stats
    return agg


# --------------------------------------------------------------------------
# 7. MAIN
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="đường dẫn bank-full.csv (bỏ trống = tự tải)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n_trials", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--n_jobs", type=int, default=-1, help="số luồng cho XGBoost khi huấn luyện")
    ap.add_argument("--quick", action="store_true", help="chạy thử: 6 lần thử, 2 seed, 8.000 mẫu")
    a = ap.parse_args()

    n_trials, seeds = a.n_trials, a.seeds
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)

    df = load_bank(a.data)
    X, y, num, cat, info = prepare(df)
    if a.quick:
        n_trials, seeds = 6, seeds[:2]
        keep = np.random.RandomState(0).choice(len(X), size=min(8000, len(X)), replace=False)
        X, y = X.iloc[keep].reset_index(drop=True), y[keep]
        info.update(n_rows=int(len(X)), positive_rate=float(y.mean()), n_positive=int(y.sum()))
    print("Dữ liệu:", info)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=a.test_size, stratify=y, random_state=42)
    spw = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    ctx = dict(Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, cat=cat, spw=spw, skf=skf, n_jobs=a.n_jobs)
    _pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)],
                             remainder="passthrough").fit(Xtr)
    info.update(n_features_after_encoding=int(len(_pre.get_feature_names_out())))
    info.update(n_train=int(len(Xtr)), n_test=int(len(Xte)),
                n_pos_train=int(ytr.sum()), n_pos_test=int(yte.sum()),
                test_positive_rate=float(yte.mean()), scale_pos_weight=spw)

    # ---- baseline: XGBoost mặc định (cùng scale_pos_weight) ----
    print("\n== Baseline (tham số mặc định của XGBoost) ==")
    base_params = dict(n_estimators=100, learning_rate=0.3, max_depth=6, subsample=1.0,
                       colsample_bytree=1.0, min_child_weight=1)
    base_cv = float(cross_val_score(build_pipeline(base_params, cat, spw, a.n_jobs), Xtr, ytr,
                                    cv=skf, scoring="roc_auc", n_jobs=1).mean())
    base_res, _, p_base = evaluate_config(base_params, ctx)
    baseline = dict(params=base_params, cv_auc=base_cv, **base_res)
    print(f"   AUC_CV={base_cv:.4f}  AUC_test={base_res['test_roc_auc']:.4f}")

    # ---- chạy các phương pháp ----
    runs, first = [], {}
    param_imp = None
    for seed in seeds:
        for m in METHODS:
            f = os.path.join(a.out, "runs", f"{m}_seed{seed}.json")
            if os.path.exists(f):
                runs.append(json.load(open(f, encoding="utf8")))
                print(f"-- bỏ qua {m} seed={seed} (đã có kết quả)")
                continue
            print(f"\n== {METHODS[m]} | seed {seed} ==")
            r, study, pipe, p_te = run_one(m, seed, ctx, n_trials)
            json.dump(r, open(f, "w", encoding="utf8"), ensure_ascii=False)
            runs.append(r)
            if seed == seeds[0]:
                first[m] = (r, pipe, p_te)
                if m == "random":
                    try:
                        param_imp = optuna.importance.get_param_importances(study)
                    except Exception as e:
                        print("Không tính được fANOVA:", e)

    # nếu chạy lại từ checkpoint, cần huấn luyện lại mô hình seed đầu để vẽ hình
    for m in METHODS:
        if m not in first:
            r = next(x for x in runs if x["method"] == m and x["seed"] == seeds[0])
            _, pipe, p_te = evaluate_config(r["best_params"], ctx)
            first[m] = (r, pipe, p_te)

    # ---- hình ----
    o = a.out
    plot_convergence(runs, base_cv, os.path.join(o, "convergence.png"))
    plot_boxplot(runs, base_cv, os.path.join(o, "boxplot_cv.png"))
    top_feats = {}
    for m in METHODS:
        plot_confusion(first[m][0], os.path.join(o, f"confusion_{m}.png"))
        top_feats[m] = plot_importance(first[m][1], m, os.path.join(o, f"importance_{m}.png"))
    plot_roc_pr({"random": first["random"][2], "tpe": first["tpe"][2], "default": p_base},
                yte, os.path.join(o, "roc_pr.png"))
    if param_imp:
        plot_param_importance(param_imp, os.path.join(o, "param_importance.png"))

    # ---- lưu kết quả ----
    all_trials = pd.DataFrame([dict(method=r["method"], seed=r["seed"], **t)
                               for r in runs for t in r["trials"]])
    all_trials.to_csv(os.path.join(o, "trials_all.csv"), index=False)
    slim = [{k: v for k, v in r.items() if k != "trials"} for r in runs]
    result = dict(
        meta=dict(python=sys.version.split()[0], platform=platform.platform(),
                  processor=platform.processor(), cpu_count=os.cpu_count(),
                  xgboost=xgboost.__version__, optuna=optuna.__version__,
                  sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__,
                  n_trials=n_trials, seeds=seeds, quick=a.quick, cv_seed=CV_SEED,
                  model_seed=MODEL_SEED, tpe_startup_trials=10, eps_converge=EPS_CONVERGE),
        data=info, baseline=baseline, runs=slim, aggregate=aggregate(runs),
        param_importance=param_imp, top_features=top_feats)
    json.dump(result, open(os.path.join(o, "results.json"), "w", encoding="utf8"),
              ensure_ascii=False, indent=2, default=float)
    print(f"\nXONG. Kết quả được lưu trong thư mục '{o}' (results.json, trials_all.csv và các file .png).")


if __name__ == "__main__":
    main()
