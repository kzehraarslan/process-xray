import os
import json
import pandas as pd
import numpy as np

INPUT_PATH = "data/events_clean.parquet"
OUTPUT_PATH = "data/prefix_features.parquet"
DICT_OUTPUT_PATH = "reports/feature_dictionary.csv"
STATS_OUTPUT_PATH = "reports/eligibility_stats.json"

PREFIX_LENGTH = 2
TARGET_EVENTS = [
    "Change Price",
    "Change Quantity",
    "Cancel Goods Receipt",
    "Cancel Invoice Receipt",
]
MIN_TOTAL_EVENTS_FOR_NEGATIVE = 3


def build_prefix_dataset(
    df: pd.DataFrame,
    prefix_length: int = PREFIX_LENGTH,
    target_events: list = TARGET_EVENTS,
    min_events_negative: int = MIN_TOTAL_EVENTS_FOR_NEGATIVE,
) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    df["event_time"] = pd.to_datetime(df["event_time"])
    df = df.sort_values(["case_id", "event_time"]).reset_index(drop=True)

    df["event_order"] = df.groupby("case_id").cumcount() + 1
    df["total_case_events"] = df.groupby("case_id")["event_order"].transform("max")

    stats = {
        "baslangic_toplam_vaka": int(df["case_id"].nunique()),
        "dislanan_kisa_vaka_prefix_alti": 0,
        "dislanan_onceden_hedef_olmus": 0,
        "dislanan_sagdan_sansurlu": 0,
        "kalan_gecerli_vaka": 0,
        "pozitif_vaka_sayisi": 0,
        "negatif_vaka_sayisi": 0,
    }

    # 1. Prefix uzunluğundan kısa vakaları dışla
    valid_prefix_mask = df["total_case_events"] >= prefix_length
    stats["dislanan_kisa_vaka_prefix_alti"] = int(df.loc[~valid_prefix_mask, "case_id"].nunique())
    df = df[valid_prefix_mask].copy()

    prefix_df = df[df["event_order"] <= prefix_length].copy()
    future_df = df[df["event_order"] > prefix_length].copy()

    # 2. Prefix içinde zaten hedef olay gerçekleşmiş vakaları dışla
    already_had_target_cases = set(
        prefix_df.loc[prefix_df["activity"].isin(target_events), "case_id"].unique()
    )
    stats["dislanan_onceden_hedef_olmus"] = len(already_had_target_cases)

    prefix_df = prefix_df[~prefix_df["case_id"].isin(already_had_target_cases)].copy()
    future_df = future_df[~future_df["case_id"].isin(already_had_target_cases)].copy()

    # 3. Etiketleme: Sadece gelecekte ara
    future_target_cases = set(
        future_df.loc[future_df["activity"].isin(target_events), "case_id"].unique()
    )

    first_events = prefix_df[prefix_df["event_order"] == 1].set_index("case_id")
    last_prefix_events = prefix_df[prefix_df["event_order"] == prefix_length].set_index("case_id")

    features = pd.DataFrame(index=last_prefix_events.index)
    features.index.name = "case_id"

    features["case_start_time"] = first_events["event_time"]
    features["prediction_time"] = last_prefix_events["event_time"]
    features["prefix_length"] = prefix_length
    features["total_case_events_internal"] = last_prefix_events["total_case_events"]
    features["label_future_event"] = features.index.isin(future_target_cases).astype(int)

    # 4. Sağdan sansür yönetimi
    right_censored_mask = (features["label_future_event"] == 0) & (
        features["total_case_events_internal"] < min_events_negative
    )
    stats["dislanan_sagdan_sansurlu"] = int(right_censored_mask.sum())
    features = features[~right_censored_mask].copy()
    features.drop(columns=["total_case_events_internal"], inplace=True)

    valid_cases = features.index
    prefix_df = prefix_df[prefix_df["case_id"].isin(valid_cases)].copy()

    # FEATURE SET A: Statik ve Mevcut Durum
    if "flow_type" in prefix_df.columns:
        features["featA_flow_type"] = first_events.loc[valid_cases, "flow_type"].fillna("UNKNOWN")
    if "spend_area" in prefix_df.columns:
        features["featA_spend_area"] = first_events.loc[valid_cases, "spend_area"].fillna("UNKNOWN")

    features["featA_last_activity"] = last_prefix_events.loc[valid_cases, "activity"]
    features["featA_elapsed_seconds"] = (
        features["prediction_time"] - features["case_start_time"]
    ).dt.total_seconds()
    features["featA_pred_hour"] = features["prediction_time"].dt.hour
    features["featA_pred_dayofweek"] = features["prediction_time"].dt.dayofweek

    # FEATURE SET B: Geçmiş Sıra ve Tekrar
    nunique_acts = prefix_df.groupby("case_id")["activity"].nunique()
    features["featB_unique_activity_count"] = nunique_acts.loc[valid_cases]
    features["featB_repeat_count"] = prefix_length - features["featB_unique_activity_count"]
    features["featB_has_repeat"] = (features["featB_repeat_count"] > 0).astype(int)

    prefix_df["time_diff"] = prefix_df.groupby("case_id")["event_time"].diff().dt.total_seconds()
    time_stats = prefix_df.groupby("case_id")["time_diff"].agg(["mean", "max"]).fillna(0)
    features["featB_mean_step_seconds"] = time_stats.loc[valid_cases, "mean"]
    features["featB_max_step_seconds"] = time_stats.loc[valid_cases, "max"]

    if prefix_length >= 2:
        prev_events = prefix_df[prefix_df["event_order"] == prefix_length - 1].set_index("case_id")
        features["featB_last2_transition"] = (
            prev_events.loc[valid_cases, "activity"].astype(str)
            + " -> "
            + features["featA_last_activity"].astype(str)
        )

    top_activities = prefix_df["activity"].value_counts().head(10).index
    act_counts = (
        prefix_df[prefix_df["activity"].isin(top_activities)]
        .pivot_table(index="case_id", columns="activity", aggfunc="size", fill_value=0)
        .reindex(valid_cases, fill_value=0)
    )
    act_counts.columns = [f"featB_cnt_{col.lower().replace(' ', '_')}" for col in act_counts.columns]
    features = pd.concat([features, act_counts], axis=1)

    features = features.reset_index()
    features["group_id"] = features["case_id"]

    stats["kalan_gecerli_vaka"] = int(len(features))
    stats["pozitif_vaka_sayisi"] = int(features["label_future_event"].sum())
    stats["negatif_vaka_sayisi"] = int((features["label_future_event"] == 0).sum())
    stats["pozitif_oran_%"] = round((stats["pozitif_vaka_sayisi"] / max(len(features), 1)) * 100, 3)

    return features, stats


def export_feature_dictionary(df_features: pd.DataFrame, path: str):
    rows = []
    for col in df_features.columns:
        if col in ["case_id", "group_id", "case_start_time", "prediction_time", "prefix_length"]:
            grup, erisim = "Metadata / Sözleşme", "Tahmin anında ve öncesinde mevcut"
        elif col == "label_future_event":
            grup, erisim = "Hedef Değişken (Target)", "Sadece offline eğitim/test"
        elif col.startswith("featA_"):
            grup, erisim = "Feature Set A (Statik & Mevcut Durum)", "prediction_time anında erişilebilir"
        elif col.startswith("featB_"):
            grup, erisim = "Feature Set B (Geçmiş Sıra & Tekrar)", "prediction_time anına kadar erişilebilir"
        else:
            grup, erisim = "Diğer", "prediction_time anında erişilebilir"
        rows.append({"feature_name": col, "feature_group": grup, "dtype": str(df_features[col].dtype), "availability": erisim})
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    raw_events = pd.read_parquet(INPUT_PATH)
    df_out, summary_stats = build_prefix_dataset(raw_events)
    df_out.to_parquet(OUTPUT_PATH, index=False)
    export_feature_dictionary(df_out, DICT_OUTPUT_PATH)
    with open(STATS_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, ensure_ascii=False, indent=2)
    print("Tamamlandı! Özet:", json.dumps(summary_stats, ensure_ascii=False, indent=2))
