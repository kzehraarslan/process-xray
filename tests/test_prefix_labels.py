import pandas as pd
from src.features.build_prefixes import build_prefix_dataset


def test_no_future_leakage_and_label_available_time():
    synthetic_data = pd.DataFrame(
        [
            {"case_id": "C1", "event_order": 1, "activity": "Create PO Item", "event_time": "2026-01-01 10:00:00+00:00", "flow_type": "3-way match, invoice before GR", "time_suspect": False},
            {"case_id": "C1", "event_order": 2, "activity": "Record Goods Receipt", "event_time": "2026-01-01 10:10:00+00:00", "flow_type": "3-way match, invoice before GR", "time_suspect": False},
            {"case_id": "C1", "event_order": 3, "activity": "Change Price", "event_time": "2026-01-05 15:00:00+00:00", "flow_type": "3-way match, invoice before GR", "time_suspect": False},
            {"case_id": "C1", "event_order": 4, "activity": "Clear Invoice", "event_time": "2026-01-06 12:00:00+00:00", "flow_type": "3-way match, invoice before GR", "time_suspect": False},

            {"case_id": "C2", "event_order": 1, "activity": "Create PO Item", "event_time": "2026-01-02 09:00:00+00:00", "flow_type": "2-way match", "time_suspect": False},
            {"case_id": "C2", "event_order": 2, "activity": "Record Invoice Receipt", "event_time": "2026-01-02 09:30:00+00:00", "flow_type": "2-way match", "time_suspect": False},
            {"case_id": "C2", "event_order": 3, "activity": "Clear Invoice", "event_time": "2026-01-03 11:00:00+00:00", "flow_type": "2-way match", "time_suspect": False},

            {"case_id": "C3", "event_order": 1, "activity": "Create PO Item", "event_time": "2026-01-03 08:00:00+00:00", "flow_type": "Consignment", "time_suspect": False},
            {"case_id": "C3", "event_order": 2, "activity": "Change Price", "event_time": "2026-01-03 08:05:00+00:00", "flow_type": "Consignment", "time_suspect": False},
            {"case_id": "C3", "event_order": 3, "activity": "Clear Invoice", "event_time": "2026-01-04 09:00:00+00:00", "flow_type": "Consignment", "time_suspect": False},

            {"case_id": "C4", "event_order": 1, "activity": "Create PO Item", "event_time": "2026-01-04 14:00:00+00:00", "flow_type": "2-way match", "time_suspect": False},
            {"case_id": "C4", "event_order": 2, "activity": "Record Invoice Receipt", "event_time": "2026-01-04 14:20:00+00:00", "flow_type": "2-way match", "time_suspect": False},

            {"case_id": "C5", "event_order": 1, "activity": "Create PO Item", "event_time": "1948-01-01 00:00:00+00:00", "flow_type": "2-way match", "time_suspect": True},
            {"case_id": "C5", "event_order": 2, "activity": "Record Invoice Receipt", "event_time": "2026-01-04 14:20:00+00:00", "flow_type": "2-way match", "time_suspect": True},
            {"case_id": "C5", "event_order": 3, "activity": "Clear Invoice", "event_time": "2026-01-05 14:20:00+00:00", "flow_type": "2-way match", "time_suspect": True},
        ]
    )

    features_df, stats = build_prefix_dataset(
        synthetic_data,
        prefix_length=2,
        target_events=["Change Price"],
        min_events_negative=3,
    )

    assert set(features_df["case_id"]) == {"C1", "C2"}
    assert stats["dislanan_time_suspect_vaka"] == 1
    assert stats["dislanan_onceden_hedef_olmus"] == 1
    assert stats["dislanan_sagdan_sansurlu"] == 1

    c1 = features_df[features_df["case_id"] == "C1"].iloc[0]
    assert c1["label_future_event"] == 1
    assert c1["label_available_time"] == pd.Timestamp("2026-01-05 15:00:00+00:00")
    assert c1["featA_elapsed_seconds"] == 600.0

    c2 = features_df[features_df["case_id"] == "C2"].iloc[0]
    assert c2["label_future_event"] == 0
    assert c2["label_available_time"] == pd.Timestamp("2026-01-03 11:00:00+00:00")
