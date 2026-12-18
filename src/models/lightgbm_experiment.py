"""LightGBM deneyi: Process X-Ray V2 donmus train/validation bolumleri.

Kullanim (proje kokunden):
    python src\\models\\lightgbm_experiment.py --package data\\processed\\Process_XRay_V2_Asli_Handoff

Kurallar (paket README'sine gore):
- Yalnizca frozen_experiments/ icindeki train/validation verisi okunur; tam tablo ve test okunmaz.
- Kategori sozlugu YALNIZCA egitim satirlarinin gozlenen degerlerinden turetilir;
  validation'daki gorulmemis kategoriler eksik (NaN) olur. Bos string gecerli kategoridir.
- Sinif agirligi egitim oranindan hesaplanir. random_state/seed = 42.
- Ayarlama yok: parametreler sabit; erken durdurma yok (validation'a gore secim yapilmaz).
- Skorlar frozen validation sirasinda hesaplanir; PR-AUC = average_precision_score.
Iki surum calisir: all23 (23 ozelligin tamami) ve no_pr_count (PR sayisi ozelligi cikarilmis).
"""
import argparse
import json
import math
import platform
import re
import time
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

SEED = 42
PR_FEATURE = "featB_cnt_create_purchase_requisition_item"
REFERENCE_VALIDATION_PR_AUC = {"V2 LR": 0.1243403, "V2 RF": 0.1656788,
                               "V2 MLP-A": 0.1682181, "V2 CatBoost": 0.1580883}
PARAMS = dict(
    n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=1.0, cat_smooth=20, min_data_per_group=100,
    random_state=SEED, n_jobs=-1, verbose=-1,
)


def load(package: Path):
    p = package / "frozen_experiments"
    m = json.loads((p / "split_manifest.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(p / "v2_train_validation.parquet").set_index("case_id", drop=False)

    def part(name):
        ids = pd.read_csv(p / f"{name}_case_ids.csv", dtype={"case_id": "string"},
                          keep_default_na=False)["case_id"]
        return df.loc[ids].copy()  # donmus sira korunur

    train, val = part("train"), part("validation")
    assert not set(train.case_id) & set(val.case_id)
    assert (len(train), len(val)) == (53408, 42532)
    return m, train, val


def alias_map(features):
    """LightGBM icin guvenli, bire bir ozellik adi eslemesi (veri degismez)."""
    mapping = {f: re.sub(r"[^0-9A-Za-z_]", "_", f) for f in features}
    assert len(set(mapping.values())) == len(mapping), "alias cakismasi"
    return mapping


def build_X(train, val, features, categorical, mapping):
    Xtr, Xva = train[features].copy(), val[features].copy()
    vocab = {}
    for c in categorical:
        if c not in features:
            continue
        tr = Xtr[c].astype(object)
        cats = sorted(pd.unique(tr.dropna()).tolist())      # sadece egitimde gozlenenler
        vocab[c] = cats
        ctype = pd.CategoricalDtype(categories=cats)
        Xtr[c] = tr.astype(ctype)
        sv = Xva[c].astype(object)
        Xva[c] = sv.where(sv.isin(cats)).astype(ctype)      # gorulmemis -> NaN
    unseen = {c: int(Xva[c].isna().sum() - val[c].isna().sum()) for c in vocab}
    Xtr = Xtr.rename(columns=mapping)
    Xva = Xva.rename(columns=mapping)
    return Xtr, Xva, vocab, unseen


def topk(y, scores, frac):
    n = len(y)
    k = math.ceil(frac * n)
    order = np.argsort(-scores, kind="stable")  # esit skorlarda donmus sira korunur
    hit = int(y[order[:k]].sum())
    return k, hit / k, hit / max(int(y.sum()), 1)


def evaluate(y, scores):
    y = np.asarray(y)
    k5, p5, r5 = topk(y, scores, 0.05)
    k10, p10, r10 = topk(y, scores, 0.10)
    pred = (scores >= 0.5).astype(int)
    return {
        "pr_auc_average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "prevalence": float(y.mean()),
        "precision_at_5pct": p5, "recall_at_5pct": r5, "k_5pct": k5,
        "precision_at_10pct": p10, "recall_at_10pct": r10, "k_10pct": k10,
        "threshold_0_5": {
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "n_predicted_positive": int(pred.sum()),
        },
    }


def run_variant(name, features, m, train, val, out_dir, stamp):
    categorical = m["categorical_features"]
    mapping = alias_map(features)
    Xtr, Xva, vocab, unseen = build_X(train, val, features, categorical, mapping)
    ytr = train["label_future_event"].to_numpy()
    yva = val["label_future_event"].to_numpy()
    spw = float((ytr == 0).sum() / (ytr == 1).sum())  # sadece egitimden
    model = lgb.LGBMClassifier(scale_pos_weight=spw, **PARAMS)
    t0 = time.time()
    model.fit(Xtr, ytr)
    fit_s = time.time() - t0
    scores = model.predict_proba(Xva)[:, 1]
    metrics = evaluate(yva, scores)
    imp = pd.Series(model.booster_.feature_importance("gain"), index=Xtr.columns)
    inv = {v: k for k, v in mapping.items()}
    imp.index = [inv[i] for i in imp.index]
    result = {
        "experiment": f"lightgbm_{name}",
        "date": stamp,
        "evaluated_on": "frozen validation only (held-out test NOT used)",
        "versions": {"lightgbm": lgb.__version__, "scikit_learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__,
                     "python": platform.python_version()},
        "seed": SEED,
        "params": {**PARAMS, "scale_pos_weight": spw},
        "fit_seconds": round(fit_s, 2),
        "n_train": len(ytr), "n_validation": len(yva),
        "train_positives": int(ytr.sum()), "validation_positives": int(yva.sum()),
        "features_used": features,
        "alias_mapping": mapping,
        "categorical_vocab_sizes_from_train": {c: len(v) for c, v in vocab.items()},
        "unseen_validation_category_values_set_to_missing": unseen,
        "metrics_validation": metrics,
        "reference_validation_pr_auc": REFERENCE_VALIDATION_PR_AUC,
        "top_features_by_gain": imp.sort_values(ascending=False).head(10).round(1).to_dict(),
        "note": ("Validation tekrar kullanildi; sonuclar kesifsel karsilastirmadir, "
                 "bagimsiz genelleme kaniti degildir. Skorlar kalibre degildir."),
    }
    out = out_dir / f"lightgbm_{stamp}_{name}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("reports/experiments"))
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    m, train, val = load(a.package)
    features = m["feature_columns"]
    assert len(features) == 23 and PR_FEATURE in features
    stamp = date.today().isoformat()
    variants = {"all23": features, "no_pr_count": [f for f in features if f != PR_FEATURE]}
    print(f"train {len(train)} (pos {int(train.label_future_event.sum())}), "
          f"validation {len(val)} (pos {int(val.label_future_event.sum())})")
    for name, feats in variants.items():
        res, out = run_variant(name, feats, m, train, val, a.out_dir, stamp)
        mt = res["metrics_validation"]
        print(f"\n[{name}] {len(feats)} ozellik, fit {res['fit_seconds']} sn")
        print(f"  PR-AUC {mt['pr_auc_average_precision']:.4f} | ROC-AUC {mt['roc_auc']:.4f} | "
              f"prevalans {mt['prevalence']:.4f}")
        print(f"  P@5% {mt['precision_at_5pct']:.4f} | P@10% {mt['precision_at_10pct']:.4f} | "
              f"R@10% {mt['recall_at_10pct']:.4f}")
        t = mt["threshold_0_5"]
        print(f"  esik 0.5: precision {t['precision']:.4f} recall {t['recall']:.4f} f1 {t['f1']:.4f}")
        print(f"  yazildi: {out}")
    print("\nReferans validation PR-AUC:", REFERENCE_VALIDATION_PR_AUC)


if __name__ == "__main__":
    main()
