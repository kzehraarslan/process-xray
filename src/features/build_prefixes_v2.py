
import os
import json

import pandas as pd


# ==========================================================
# CONFIGURATION
# ==========================================================

INPUT_PATH = "data/processed/events_clean.parquet"
FALLBACK_INPUT_PATH = "data/samples/events_sample.csv"

OUTPUT_PATH = "data/processed/prefix_features_v2.parquet"
DICT_OUTPUT_PATH = "reports/feature_dictionary_v2.csv"
STATS_OUTPUT_PATH = "reports/eligibility_stats_v2.json"

PREFIX_LENGTH = 2

TARGET_EVENTS = [
    "Change Price",
    "Change Quantity",
    "Cancel Goods Receipt",
    "Cancel Invoice Receipt",
]

HORIZON_DAYS = 60

# Muhafazakar gozlem siniri:
# 17 Ocak 2019, 00:00 UTC.
# Ekip onayi olmadan degistirilmemeli.
CUTOFF_DATE = pd.Timestamp("2019-01-17", tz="UTC")


# ==========================================================
# DATA LOADING
# ==========================================================

def load_events(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)

    return pd.read_csv(path)


# ==========================================================
# PREFIX DATASET GENERATION
# ==========================================================

def build_prefix_dataset_v2(
    df: pd.DataFrame,
    prefix_length: int = PREFIX_LENGTH,
    target_events: list = TARGET_EVENTS,
    horizon_days: int = HORIZON_DAYS,
    cutoff_date: pd.Timestamp = CUTOFF_DATE,
):
    df = df.copy()

    required_columns = {
        "case_id",
        "activity",
        "event_time",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Eksik olay kolonlari: {sorted(missing)}"
        )

    df["event_time"] = pd.to_datetime(
        df["event_time"],
        utc=True,
        errors="coerce",
    )

    stats = {
        "baslangic_toplam_vaka": int(df["case_id"].nunique()),
        "dislanan_time_suspect_vaka": 0,
        "dislanan_time_suspect_olay": 0,
        "horizon_days": int(horizon_days),
        "cutoff_date": str(cutoff_date),
        "dislanan_kisa_vaka_prefix_alti": 0,
        "dislanan_onceden_hedef_olmus": 0,
        "dislanan_sagdan_sansurlu_pencere_disi": 0,
        "dislanan_hedef_zaman_belirsizligi": 0,
        "kalan_gecerli_vaka": 0,
        "pozitif_vaka_sayisi": 0,
        "negatif_vaka_sayisi": 0,
        "pozitif_oran_%": 0.0,
    }

    # ------------------------------------------------------
    # 1. SUSPECT TIME FILTER
    # ------------------------------------------------------

    if "time_suspect" in df.columns:
        suspect_mask = df["time_suspect"].eq(True)

        suspect_cases = set(
            df.loc[suspect_mask, "case_id"].unique()
        )

        stats["dislanan_time_suspect_vaka"] = len(
            suspect_cases
        )

        stats["dislanan_time_suspect_olay"] = int(
            suspect_mask.sum()
        )

        df = df[
            ~df["case_id"].isin(suspect_cases)
        ].copy()

    if df["event_time"].isna().any():
        raise ValueError(
            "Filtre sonrasi gecersiz event_time bulundu."
        )

    # ------------------------------------------------------
    # 2. PRESERVE EVENT ORDER
    # ------------------------------------------------------

    sort_col = (
        "event_order"
        if "event_order" in df.columns
        else "event_time"
    )

    df = df.sort_values(
        ["case_id", sort_col],
        kind="mergesort",
    ).reset_index(drop=True)

    df["event_order"] = (
        df.groupby("case_id").cumcount() + 1
    )

    df["total_case_events"] = (
        df.groupby("case_id")["event_order"]
        .transform("max")
    )

    # ------------------------------------------------------
    # 3. MINIMUM PREFIX LENGTH
    # ------------------------------------------------------

    valid_prefix_mask = (
        df["total_case_events"] >= prefix_length
    )

    stats["dislanan_kisa_vaka_prefix_alti"] = int(
        df.loc[
            ~valid_prefix_mask,
            "case_id",
        ].nunique()
    )

    df = df[valid_prefix_mask].copy()

    prefix_df = df[
        df["event_order"] <= prefix_length
    ].copy()

    future_df = df[
        df["event_order"] > prefix_length
    ].copy()

    # ------------------------------------------------------
    # 4. EXCLUDE TARGETS ALREADY IN PREFIX
    # ------------------------------------------------------

    already_had = set(
        prefix_df.loc[
            prefix_df["activity"].isin(target_events),
            "case_id",
        ].unique()
    )

    stats["dislanan_onceden_hedef_olmus"] = len(
        already_had
    )

    prefix_df = prefix_df[
        ~prefix_df["case_id"].isin(already_had)
    ].copy()

    future_df = future_df[
        ~future_df["case_id"].isin(already_had)
    ].copy()

    # ------------------------------------------------------
    # 5. PREDICTION TIME
    # ------------------------------------------------------

    first_events = prefix_df[
        prefix_df["event_order"] == 1
    ].set_index("case_id")

    last_prefix_events = prefix_df[
        prefix_df["event_order"] == prefix_length
    ].set_index("case_id")

    valid_cases = last_prefix_events.index

    features = pd.DataFrame(index=valid_cases)

    features.index.name = "case_id"

    features["case_start_time"] = (
        first_events.loc[
            valid_cases,
            "event_time",
        ]
    )

    features["prediction_time"] = (
        last_prefix_events["event_time"]
    )

    features["prefix_length"] = prefix_length

    # ------------------------------------------------------
    # 6. FIXED 60-DAY LABEL MATURITY
    # ------------------------------------------------------

    horizon_delta = pd.Timedelta(
        days=horizon_days
    )

    features["label_available_time"] = (
        features["prediction_time"] + horizon_delta
    )

    uncensored_mask = (
        features["label_available_time"] <= cutoff_date
    )

    stats[
        "dislanan_sagdan_sansurlu_pencere_disi"
    ] = int((~uncensored_mask).sum())

    features = features[
        uncensored_mask
    ].copy()

    valid_cases = features.index

    prefix_df = prefix_df[
        prefix_df["case_id"].isin(valid_cases)
    ].copy()

    future_df = future_df[
        future_df["case_id"].isin(valid_cases)
    ].copy()

    # ------------------------------------------------------
    # 7. AMBIGUOUS TARGET TIMESTAMP CHECK
    # ------------------------------------------------------

    future_targets = future_df[
        future_df["activity"].isin(target_events)
    ].copy()

    target_prediction_time = (
        future_targets["case_id"].map(
            features["prediction_time"]
        )
    )

    # The target is later in XES order, but its timestamp
    # is equal to or earlier than the prediction timestamp.
    # Such cases are excluded, not relabeled as negative.

    ambiguous_mask = (
        future_targets["event_time"]
        <= target_prediction_time
    )

    ambiguous_case_ids = set(
        future_targets.loc[
            ambiguous_mask,
            "case_id",
        ].unique()
    )

    stats[
        "dislanan_hedef_zaman_belirsizligi"
    ] = len(ambiguous_case_ids)

    features = features[
        ~features.index.isin(ambiguous_case_ids)
    ].copy()

    valid_cases = features.index

    prefix_df = prefix_df[
        prefix_df["case_id"].isin(valid_cases)
    ].copy()

    future_targets = future_targets[
        future_targets["case_id"].isin(valid_cases)
    ].copy()

    # ------------------------------------------------------
    # 8. 60-DAY BINARY LABEL
    # ------------------------------------------------------

    target_prediction_time = (
        future_targets["case_id"].map(
            features["prediction_time"]
        )
    )

    target_window_end = (
        future_targets["case_id"].map(
            features["label_available_time"]
        )
    )

    valid_target_mask = (
        (future_targets["event_time"] > target_prediction_time)
        &
        (future_targets["event_time"] <= target_window_end)
    )

    valid_targets = future_targets[
        valid_target_mask
    ]

    positive_cases = set(
        valid_targets["case_id"].unique()
    )

    features["label_future_event"] = (
        features.index.isin(positive_cases)
        .astype(int)
    )

    # ------------------------------------------------------
    # 9. FEATURE SET A
    # ------------------------------------------------------

    if "flow_type" in prefix_df.columns:
        features["featA_flow_type"] = (
            first_events.loc[
                valid_cases,
                "flow_type",
            ].fillna("UNKNOWN")
        )

    if "spend_area" in prefix_df.columns:
        features["featA_spend_area"] = (
            first_events.loc[
                valid_cases,
                "spend_area",
            ].fillna("UNKNOWN")
        )

    features["featA_first_activity"] = (
        first_events.loc[
            valid_cases,
            "activity",
        ]
    )

    features["featA_last_activity"] = (
        last_prefix_events.loc[
            valid_cases,
            "activity",
        ]
    )

    features["featA_elapsed_seconds"] = (
        features["prediction_time"]
        - features["case_start_time"]
    ).dt.total_seconds()

    features["featA_pred_hour"] = (
        features["prediction_time"].dt.hour
    )

    features["featA_pred_dayofweek"] = (
        features["prediction_time"].dt.day_of_week
    )

    # ------------------------------------------------------
    # 10. FEATURE SET B
    # ------------------------------------------------------

    nunique_acts = (
        prefix_df.groupby("case_id")["activity"]
        .nunique()
    )

    features["featB_unique_activity_count"] = (
        nunique_acts.loc[valid_cases]
    )

    features["featB_repeat_count"] = (
        prefix_length
        - features["featB_unique_activity_count"]
    )

    features["featB_has_repeat"] = (
        features["featB_repeat_count"] > 0
    ).astype(int)

    prefix_df["time_diff"] = (
        prefix_df.groupby("case_id")["event_time"]
        .diff()
        .dt.total_seconds()
    )

    time_stats = (
        prefix_df.groupby("case_id")["time_diff"]
        .agg(["mean", "max"])
        .fillna(0)
    )

    features["featB_mean_step_seconds"] = (
        time_stats.loc[valid_cases, "mean"]
    )

    features["featB_max_step_seconds"] = (
        time_stats.loc[valid_cases, "max"]
    )

    if prefix_length >= 2:
        prev_events = prefix_df[
            prefix_df["event_order"] == prefix_length - 1
        ].set_index("case_id")

        features["featB_last2_transition"] = (
            prev_events.loc[
                valid_cases,
                "activity",
            ].astype(str)
            + " -> "
            + features["featA_last_activity"].astype(str)
        )

    top_acts = (
        prefix_df["activity"]
        .value_counts()
        .head(10)
        .index
    )

    act_counts = (
        prefix_df[
            prefix_df["activity"].isin(top_acts)
        ]
        .pivot_table(
            index="case_id",
            columns="activity",
            aggfunc="size",
            fill_value=0,
        )
        .reindex(
            valid_cases,
            fill_value=0,
        )
    )

    act_counts.columns = [
        f"featB_cnt_{c.lower().replace(' ', '_')}"
        for c in act_counts.columns
    ]

    features = pd.concat(
        [features, act_counts],
        axis=1,
    ).reset_index()

    features["group_id"] = features["case_id"]

    # ------------------------------------------------------
    # 11. FINAL STATISTICS
    # ------------------------------------------------------

    stats["kalan_gecerli_vaka"] = int(
        len(features)
    )

    stats["pozitif_vaka_sayisi"] = int(
        features["label_future_event"].sum()
    )

    stats["negatif_vaka_sayisi"] = int(
        (features["label_future_event"] == 0).sum()
    )

    stats["pozitif_oran_%"] = round(
        (
            stats["pozitif_vaka_sayisi"]
            / max(len(features), 1)
        ) * 100,
        3,
    )

    return features, stats


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":
    os.makedirs(
        "data/processed",
        exist_ok=True,
    )

    os.makedirs(
        "reports",
        exist_ok=True,
    )

    input_file = (
        INPUT_PATH
        if os.path.exists(INPUT_PATH)
        else FALLBACK_INPUT_PATH
    )

    print(f"Veri okunuyor: {input_file}")

    raw_events = load_events(input_file)

    df_out, summary_stats = (
        build_prefix_dataset_v2(raw_events)
    )

    df_out.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    try:
        from src.features.build_prefixes import (
            export_feature_dictionary,
        )
    except ModuleNotFoundError:
        from build_prefixes import (
            export_feature_dictionary,
        )

    export_feature_dictionary(
        df_out,
        DICT_OUTPUT_PATH,
    )

    with open(
        STATS_OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary_stats,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(
        "60 gunluk v2 ozellik tablosu olusturuldu:",
        OUTPUT_PATH,
    )

    print(
        json.dumps(
            summary_stats,
            ensure_ascii=False,
            indent=2,
        )
    )
