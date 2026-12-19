"""Six-setting V3 benchmark: native XGBoost, entity MLP, compact FT-Transformer.

Python 3.12 + requirements-benchmark-v3.txt:
  python -B -m src.models.benchmark_architectures_v3 --stage inner
  python -B -m src.models.benchmark_architectures_v3 --stage final
New files only. Completed inner/final fits are cached with hashes, allowing
interruption recovery without repeating models or selecting against outer data.
"""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import f1_score

from src.features.build_context_v3 import build_context_v3
from src.models.optimize_catboost_v3 import (
    ROOT, case_hash, identity_status, load_training_only, native_context, score_metrics,
    sha, temporal_folds,
)
from src.models.train_catboost_v2 import load_train_validation
from src.models.train_context_v3 import categorical_columns
from src.models.train_mlp_context_v3 import verified_context
from src.models.tabular_neural_v3 import TabularEncoder, EntityEmbeddingMLP, CompactFTTransformer, fit_network, predict

OUT = ROOT / "data/processed/v3_architecture_benchmark"
REPORTS = ROOT / "reports"
NAME = "v3_architecture_benchmark"
SOURCE = ROOT / "data/processed/prefix_features_v2.parquet"
EVENTS = ROOT / "data/processed/events_clean.parquet"
REFERENCE = ROOT / "reports/v3_business_context_results.json"
COMMON_NN = dict(learning_rate=.001, weight_decay=.001, dropout=.2, batch_size=512,
                 categorical_dropout=.05, seed=42, max_epochs=80, patience=10, min_delta=.0001)
SETTINGS = [
    {"name": "xgb_depth4", "family": "xgboost", "config": dict(max_depth=4, n_estimators=500, learning_rate=.04, reg_lambda=10., min_child_weight=5., imbalance="none")},
    {"name": "xgb_depth6", "family": "xgboost", "config": dict(max_depth=6, n_estimators=400, learning_rate=.04, reg_lambda=10., min_child_weight=10., imbalance="none")},
    {"name": "xgb_depth4_sqrt", "family": "xgboost", "config": dict(max_depth=4, n_estimators=500, learning_rate=.04, reg_lambda=10., min_child_weight=5., imbalance="sqrt")},
    {"name": "entity_sqrt", "family": "entity", "config": dict(COMMON_NN, architecture="entity", imbalance="sqrt")},
    {"name": "entity_unweighted", "family": "entity", "config": dict(COMMON_NN, architecture="entity", imbalance="none")},
    {"name": "ft_compact", "family": "transformer", "config": dict(COMMON_NN, architecture="transformer", imbalance="sqrt", learning_rate=.0005,
        weight_decay=.01, dropout=.15, max_epochs=50, patience=8, token_dim=16)},
]


def report_path(suffix):
    return REPORTS / (NAME+suffix)


def save(file, value):
    with Path(file).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read(file):
    return json.loads(Path(file).read_text())


def metrics(y, scores):
    return {**score_metrics(y, scores), "f1_at_0_5": float(f1_score(y, np.asarray(scores) >= .5, zero_division=0))}


def prefix_events(base):
    return pd.read_parquet(EVENTS, columns=["case_id", "event_order", "event_time", "resource", "cum_net_worth_eur"],
                           filters=[("event_order", "<=", 2), ("case_id", "in", base.case_id.tolist())])


def training_data(reference):
    base = load_training_only(SOURCE, reference["results"]["V2"]["feature_columns"]).reset_index(drop=True)
    if case_hash(base) != reference["partition_hashes"]["train"] or len(base) != 53408:
        raise ValueError("Original training membership/order changed")
    events = prefix_events(base)
    augmented = build_context_v3(base, events)
    pd.testing.assert_frame_equal(augmented[list(base)], base, check_exact=True)
    X = native_context(base, augmented, reference["results"]["V2"]["feature_columns"])
    if list(X) != reference["results"]["V3-event-context"]["feature_columns"]:
        raise ValueError("V3 feature definitions/order changed")
    return base, events, X


def xgb_vocabulary(X, cats):
    return {column: sorted(set(X[column].dropna().astype(object))) for column in cats}


def xgb_frame(X, vocabulary):
    result = X.copy(deep=True)
    for col, levels in vocabulary.items():
        # Native categorical partitioning with training-only level definitions.
        # Unseen identities become NaN and take the native missing branch.
        values = X[col].astype(object)
        values = values.where(values.isin(levels), np.nan)
        result[col] = pd.Categorical(values, categories=levels)
    return result


def fit_xgb(X, y, config, cats):
    start = perf_counter()
    vocab = xgb_vocabulary(X, cats)
    imbalance = config["imbalance"]
    weight = float(np.sqrt((len(y)-np.sum(y))/np.sum(y))) if imbalance == "sqrt" else 1.
    parameters = {k: v for k, v in config.items() if k != "imbalance"}
    parameters.update(tree_method="hist", enable_categorical=True, objective="binary:logistic", eval_metric="logloss",
                      n_jobs=2, random_state=42, subsample=.8, colsample_bytree=.9, max_cat_to_onehot=4,
                      scale_pos_weight=weight, verbosity=0)
    model = xgb.XGBClassifier(**parameters)
    model.fit(xgb_frame(X, vocab), y)
    return model, vocab, {"training_seconds_including_preprocessing_and_inner_monitoring": perf_counter()-start,
                          "parameters": parameters, "iterations": int(model.n_estimators),
                          "convergence_status": "fixed tree budget; no early stopping or outer eval_set"}


def resource_groups(X_fit, X_eval, y, scores):
    status = identity_status(X_fit.ctxV3_resource_1, X_eval.ctxV3_resource_1)
    return {name: metrics(np.asarray(y)[status == name], np.asarray(scores)[status == name])
            for name in ("seen", "unseen", "missing") if (status == name).any()}


def source_hashes():
    names = [SOURCE, EVENTS, REFERENCE, ROOT / "data/processed/v3_paired_validation_predictions.parquet",
             ROOT / "data/processed/best_baseline_model_v2.joblib", ROOT / "src/features/build_context_v3.py"]
    return {str(p.relative_to(ROOT)): sha(p) for p in names}


def assert_unchanged(checksums):
    for name, digest in checksums.items():
        if sha(ROOT/name) != digest:
            raise ValueError("Protected source changed: "+name)


def inner():
    if report_path("_selection.json").exists():
        raise FileExistsError("Selection already exists; no new search permitted")
    reference = read(REFERENCE)
    base, events, X = training_data(reference)
    cats = categorical_columns(X.columns)
    folds = temporal_folds(base)
    OUT.mkdir(parents=True, exist_ok=True)
    plan = {"settings": SETTINGS, "folds": [meta for _, _, meta in folds],
            "training_case_id_sha256": case_hash(base), "feature_columns": list(X),
            "selection_rule": "Per architecture, maximize macro mean inner-fold sklearn Average Precision; exact ties use mean P@10 then configuration name. Final neural epochs=rounded median best inner epoch, minimum 1.",
            "preprocessing": "Fit observed vocabularies and signed-log numeric median/mean/std exclusively on each inner fit partition. XGBoost native categories with train-only levels and unseen=>missing. Neural UNK=0, actual null=1; empty strings and literal NONE preserved; train-only category dropout 5% teaches UNK.",
            "neural_early_stopping": "Only explicit chronological inner evaluations, AP min_delta=0.0001, restore best weights; patience 10/entity or 8/FT. Final all-training refits use fixed inner-selected epochs, no outer early stopping.",
            "no_random_validation_split": True,
            "training_shuffle": "Only optimization minibatches shuffle within fit rows, fixed seed; partition membership is chronological and label-mature.",
            "outer_validation_loaded_before_selection": False, "source_and_protected_sha256": source_hashes(),
            "runtime": {"python": platform.python_version(), "pytorch": torch.__version__, "xgboost": xgb.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__, "device": "CPU", "threads": 2},
            "scope": "Same 27 V3 features built by unchanged event-1/event-2 builder; no retrospective trace fields, test rows, or future event attributes.",
            "code_sha256": {"orchestrator": sha(__file__), "neural": sha(ROOT/"src/models/tabular_neural_v3.py")},
            "references": ["https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html",
                           "https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html"]}
    if report_path("_plan.json").exists():
        if read(report_path("_plan.json")) != plan:
            raise ValueError("Existing plan differs; refusing changed search")
    else:
        save(report_path("_plan.json"), plan)
    results = []
    for setting in SETTINGS:
        records = []
        for index, (fit, val, meta) in enumerate(folds, 1):
            checkpoint = OUT/f'{setting["name"]}_fold{index}.json'
            if checkpoint.exists():
                record = read(checkpoint)
                if record["setting"] != setting or record["fold"] != meta:
                    raise ValueError("Cached fit differs from plan")
            else:
                A, B = X.iloc[fit], X.iloc[val]
                a, b = base.label_future_event.iloc[fit].to_numpy(), base.label_future_event.iloc[val].to_numpy()
                if setting["family"] == "xgboost":
                    model, transform, info = fit_xgb(A, a, setting["config"], cats)
                    scores = model.predict_proba(xgb_frame(B, transform))[:, 1]
                else:
                    model, transform, info = fit_network(A, a, setting["config"], cats, evaluation=(B, b))
                    scores = predict(model, transform.transform(B))
                predictions = OUT/f'{setting["name"]}_fold{index}_predictions.parquet'
                if predictions.exists():
                    raise FileExistsError(predictions)
                pd.DataFrame({"case_id": base.case_id.iloc[val].to_numpy(), "label": b, "score": scores}).to_parquet(predictions, index=False)
                record = {"setting": setting, "fold": meta, "training": info, "metrics": metrics(b, scores),
                          "resource1": resource_groups(A, B, b, scores), "predictions_sha256": sha(predictions)}
                save(checkpoint, record)
            records.append(record)
            print(f'{setting["name"]} fold {index}: AP={record["metrics"]["average_precision"]:.5f}, '
                  f'P10={record["metrics"]["precision_top10"]:.5f}, '
                  f'fit={record["training"]["training_seconds_including_preprocessing_and_inner_monitoring"]:.1f}s, '
                  f'best_epoch={record["training"].get("best_epoch", "n/a")}', flush=True)
        results.append({"setting": setting, "folds": records,
                        "mean_average_precision": float(np.mean([r["metrics"]["average_precision"] for r in records])),
                        "sd_average_precision": float(np.std([r["metrics"]["average_precision"] for r in records])),
                        "mean_precision_top10": float(np.mean([r["metrics"]["precision_top10"] for r in records]))})
    selected = []
    for family in ("xgboost", "entity", "transformer"):
        candidates = [r for r in results if r["setting"]["family"] == family]
        best = sorted(candidates, key=lambda r: (-r["mean_average_precision"], -r["mean_precision_top10"], r["setting"]["name"]))[0]
        epochs = None if family == "xgboost" else max(1, int(np.rint(np.median([r["training"]["best_epoch"] for r in best["folds"]]))))
        selected.append({"setting": best["setting"], "fixed_final_epochs": epochs,
                         "mean_inner_ap": best["mean_average_precision"], "mean_inner_precision_top10": best["mean_precision_top10"]})
    assert_unchanged(plan["source_and_protected_sha256"])
    save(report_path("_selection.json"), {"plan_sha256": sha(report_path("_plan.json")), "selected": selected,
        "inner_results": results, "selection_used_original_training_only": True,
        "main_validation_labels_or_features_accessed": False})
    print("FROZEN TRAINING-ONLY SELECTION: "+json.dumps(selected), flush=True)


def restore_encoder(state):
    encoder = TabularEncoder(state["categorical"])
    for key in ("columns", "numerical", "vocabularies"):
        setattr(encoder, key, state[key])
    for key in ("medians", "means", "scales"):
        setattr(encoder, key, np.asarray(state[key], dtype=np.float64))
    return encoder


def final_fit(selection, X, y, cats):
    setting = selection["setting"]
    stem = setting["name"]+"_final"
    checkpoint = OUT/(stem+".json")
    if checkpoint.exists():
        saved = read(checkpoint)
        if saved["selection"] != selection:
            raise ValueError("Final fit checkpoint differs from frozen choice")
        for file, digest in saved["files"].items():
            if sha(OUT/file) != digest:
                raise ValueError("Cached final artifact altered")
        if setting["family"] == "xgboost":
            model = xgb.XGBClassifier()
            model.load_model(OUT/(stem+".ubj"))
            transform = read(OUT/(stem+"_preprocessing.json"))
        else:
            transform = restore_encoder(read(OUT/(stem+"_preprocessing.json")))
            cls = EntityEmbeddingMLP if setting["family"] == "entity" else CompactFTTransformer
            model = cls(transform.cardinalities, len(transform.numerical), **setting["config"])
            model.load_state_dict(torch.load(OUT/(stem+".pt"), map_location="cpu", weights_only=True))
        return model, transform, saved
    if any(OUT.glob(stem+".*")) or (OUT/(stem+"_preprocessing.json")).exists():
        raise FileExistsError("Incomplete fit checkpoint; refusing to overwrite artifacts")
    if setting["family"] == "xgboost":
        model, transform, info = fit_xgb(X, y, setting["config"], cats)
        artifact = OUT/(stem+".ubj")
        model.save_model(artifact)
        preprocessing = transform
    else:
        model, transform, info = fit_network(X, y, setting["config"], cats, fixed_epochs=selection["fixed_final_epochs"])
        artifact = OUT/(stem+".pt")
        torch.save(model.state_dict(), artifact)
        preprocessing = transform.state()
    preprocessing_file = OUT/(stem+"_preprocessing.json")
    save(preprocessing_file, preprocessing)
    saved = {"selection": selection, "training": info,
             "files": {p.name: sha(p) for p in (artifact, preprocessing_file)}}
    save(checkpoint, saved)
    print(f'{setting["name"]} final fit: {info["training_seconds_including_preprocessing_and_inner_monitoring"]:.1f}s', flush=True)
    return model, transform, saved


def final():
    if report_path("_results.json").exists() or report_path("_report.md").exists():
        raise FileExistsError("Outer evaluation already completed; no further comparison")
    plan, selection = read(report_path("_plan.json")), read(report_path("_selection.json"))
    if sha(report_path("_plan.json")) != selection["plan_sha256"]:
        raise ValueError("Plan changed after training-only selection")
    assert_unchanged(plan["source_and_protected_sha256"])
    reference = read(REFERENCE)
    base, train_events, X = training_data(reference)
    cats = categorical_columns(X.columns)
    # Refit ALL selected architectures before reading any main validation rows.
    fitted = [(item, *final_fit(item, X, base.label_future_event.to_numpy(), cats)) for item in selection["selected"]]
    train, validation = load_train_validation(SOURCE, reference["results"]["V2"]["feature_columns"])
    train, validation = train.reset_index(drop=True), validation.reset_index(drop=True)
    pd.testing.assert_frame_equal(base, train, check_exact=True)
    train_context, val_context = verified_context(train, validation, pd.concat([train_events, prefix_events(validation)], ignore_index=True), reference["partition_hashes"])
    B = native_context(validation, val_context, reference["results"]["V2"]["feature_columns"])
    y = validation.label_future_event.to_numpy()
    paired = pd.read_parquet(ROOT/"data/processed/v3_paired_validation_predictions.parquet", columns=["case_id", "prediction_time", "validation_label", "score_v3"])
    if paired.case_id.tolist() != validation.case_id.tolist() or not np.array_equal(paired.validation_label, y):
        raise ValueError("Baseline predictions not aligned to frozen validation")
    baseline = {"metrics": metrics(y, paired.score_v3.to_numpy()),
                "resource1": resource_groups(X, B, y, paired.score_v3.to_numpy()),
                "training_seconds_historical": reference["results"]["V3-event-context"]["training_seconds"]}
    for key, old in (("average_precision", "pr_auc"), ("roc_auc", "roc_auc"), ("precision_top10", "precision_top10")):
        if not np.isclose(baseline["metrics"][key], reference["results"]["V3-event-context"]["validation_metrics"][old], rtol=0, atol=1e-12):
            raise ValueError("Saved CatBoost baseline does not reproduce")
    outcomes = []
    for item, model, transform, fit in fitted:
        name = item["setting"]["name"]
        scores_file = OUT/(name+"_validation_predictions.parquet")
        if scores_file.exists():
            # Recovery after a later failure: metrics only; never rerun this model.
            scored = pd.read_parquet(scores_file)
            if scored.case_id.tolist() != validation.case_id.tolist() or not np.array_equal(scored.validation_label, y):
                raise ValueError("Cached outer predictions are misaligned")
            scores = scored.score.to_numpy()
        else:
            scores = model.predict_proba(xgb_frame(B, transform))[:, 1] if item["setting"]["family"] == "xgboost" else predict(model, transform.transform(B))
            scored = validation[["case_id", "prediction_time"]].copy()
            scored["validation_label"], scored["score"] = y, scores
            scored.to_parquet(scores_file, index=False)
        measured = metrics(y, scores)
        outcome = {"selection": item, "training": fit["training"], "metrics": measured,
                   "resource1": resource_groups(X, B, y, scores),
                   "delta_vs_catboost": {key: measured[key]-baseline["metrics"][key]
                       for key in ("average_precision", "roc_auc", "precision_top5", "precision_top10", "recall_top10", "f1_at_0_5")},
                   "predictions_sha256": sha(scores_file), "artifacts": fit["files"]}
        outcomes.append(outcome)
        print(name+" "+json.dumps(measured), flush=True)
    assert_unchanged(plan["source_and_protected_sha256"])
    result = {"plan": plan, "selection": selection, "baseline_catboost": baseline, "results": outcomes,
              "selection_json_sha256": sha(report_path("_selection.json")),
              "validation_case_id_sha256": case_hash(validation), "evaluation_threshold": .5,
              "outer_candidate_model_evaluations": len(outcomes), "held_out_test_labels_accessed": False,
              "sources_and_existing_artifacts_unchanged": True,
              "claim_limit": "Historically reused validation, not independent confirmation; test was previously inspected historically but not accessed in this experiment. No outer-based retuning or model replacement."}
    save(report_path("_results.json"), result)
    write_report(result)


def write_report(result):
    lines = ["# V3 architecture benchmark", "", "Configuration selection used original training cases only; frozen main validation is historically reused and is not independent confirmation.", "",
             "All models use the same 27 V3 features and frozen 53,408 training / 42,532 validation cases. No held-out labels, retrospective features, target changes, LightGBM fits or deployment edits.", "",
             "## Training-only selection", "", "Three reused label-mature March inner windows, with 3,162/6,403/10,367 fit cases and 4,144/3,860/2,652 evaluation cases. Fit labels mature strictly before each evaluation start; original group IDs do not cross fit/evaluation. Eval windows are disjoint. Almost all original training cases start in January, limiting both fit size and temporal coverage.", "",
             "| Configuration | Mean inner AP | Fold AP SD | Mean inner P@10 | Best epochs per fold |", "|---|---:|---:|---:|---|"]
    for row in result["selection"]["inner_results"]:
        epochs = '/'.join(str(f["training"].get("best_epoch", "fixed trees")) for f in row["folds"])
        lines.append(f'| {row["setting"]["name"]} | {row["mean_average_precision"]:.5f} | {row["sd_average_precision"]:.5f} | {row["mean_precision_top10"]:.5f} | {epochs} |')
    lines += ["", "The six fixed settings comprise three native-categorical XGBoost configurations, two entity-network loss-weight settings, and one compact FT-style configuration. AP is sklearn average_precision_score. Neural inner early stopping restores the best weights; final epochs are the rounded median best inner epoch. Final refits use all original training cases and no outer early stopping. There is no random validation split; minibatch shuffling occurs only inside fit rows.", "",
              "## Frozen validation comparison", "", "| Model | AP | ROC-AUC | P@5 | P@10 | R@10 | F1 at 0.5 | Fit seconds* |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def table_row(name, metrics, seconds):
        return f'| {name} | '+ ' | '.join(f'{metrics[k]:.5f}' for k in ("average_precision", "roc_auc", "precision_top5", "precision_top10", "recall_top10", "f1_at_0_5"))+f' | {seconds:.1f} |'
    lines.append(table_row("V3 CatBoost (saved baseline)", result["baseline_catboost"]["metrics"], result["baseline_catboost"]["training_seconds_historical"]))
    for row in result["results"]:
        lines.append(table_row(row["selection"]["setting"]["name"], row["metrics"], row["training"]["training_seconds_including_preprocessing_and_inner_monitoring"]))
    lines += ["", "*Final fit times include preprocessing; CatBoost's value is historical and not a controlled timing comparison. Top-k uses ceil(fraction × cohort size) with stable descending scores. F1 uses an evaluation convention of 0.5, not a validated risk threshold. Scores are uncalibrated.", "",
              "| Model | Seen resource-1 AP | Unseen resource-1 AP | Seen P@10 | Unseen P@10 |", "|---|---:|---:|---:|---:|"]
    for name, row in [("V3 CatBoost", result["baseline_catboost"])] + [(r["selection"]["setting"]["name"], r) for r in result["results"]]:
        groups = row["resource1"]
        lines.append(f'| {name} | {groups["seen"]["average_precision"]:.5f} | {groups["unseen"]["average_precision"]:.5f} | {groups["seen"]["precision_top10"]:.5f} | {groups["unseen"]["precision_top10"]:.5f} |')
    lines += ["", "Seen/unseen identity membership is always relative to raw original training identities, not transformed tokens. Missing/blank/NONE is separate. Group counts, positives, prevalence, lift and instability flags are in JSON; top-k is recomputed within each group.", "",
              "## Architecture and preprocessing", "",
              "XGBoost uses hist/native categorical partitions, observed training-only vocabularies and unseen=>native missing. Legitimate empty strings and literal NONE remain categories. The search contrasts depth 4/6 and unit/square-root class weighting. No one-hot explosion or leaked target encoding. [Native categorical documentation](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html).", "",
              "The entity network learns per-column embeddings (width min(16, ceil(sqrt(cardinality))), minimum 2), concatenated with 20 standardized numeric features. Backbone: 128/64 GELU units, LayerNorm and dropout 0.2; AdamW (lr 0.001, weight decay 0.001), gradient clipping. It differs from the earlier scikit-learn one-hot single-layer MLP in representation, architecture, optimizer, regularization, and explicit temporal early stopping.", "",
              "The compact FT-style model uses one pre-norm Transformer block, token width 16, two attention heads, FFN width 64, learned numeric/categorical feature tokens and CLS pooling; AdamW lr 0.0005, weight decay 0.01, dropout 0.15. It is a modest FT-inspired implementation, not an exact reference-paper reproduction or pretrained model. No additional Transformer package or pretrained download.", "",
              "Both neural encoders fit vocabularies and numeric medians/means/std only on fit rows. Signed log1p handles two recorded amounts and three time features, including negative amounts; standardized values have a fixed [-10,10] bound. UNK index 0 and actual-null index 1 are distinct from empty strings; 5% training-only categorical dropout trains the unknown embeddings. Loss weighting is either unit or sqrt(negative/positive), derived from fit labels only. Training histories record loss/AP and early-stop/budget status; final fixed epochs are not proof of convergence.", "",
              "## Reproduction and limits", "",
              "Python 3.12, requirements-benchmark-v3.txt. Run python -B -m src.models.benchmark_architectures_v3 --stage inner, then --stage final. Selection is written before any main validation rows are loaded. All chosen final models are fit before outer access; cached hashes prevent repeating completed fits/evaluations on recovery. Details, exact configurations, seeds, input/ID/code hashes, histories and deltas are in plan/selection/results JSON. New artifacts and per-case predictions are in data/processed/v3_architecture_benchmark/ (Git-ignored).", "",
              "Single seed, small January fit sets and March inner windows limit transfer. Frozen outer validation contains June–August, with no September/October cohort under existing maturity rules. No result establishes post-shift generalization. Validation has been repeatedly reused and the historical test was previously inspected; neither is fresh independent confirmation. No outer-based configuration changes, artifact replacement, dashboard changes, commits or pushes."]
    with report_path("_report.md").open("x") as stream:
        stream.write("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["inner", "final"], required=True)
    args = parser.parse_args()
    inner() if args.stage == "inner" else final()
