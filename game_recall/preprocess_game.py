#!/usr/bin/env python3
"""Convert game behavior logs into Meta DatasetV2 target-prefix CSV files.

Input: user_id,app_id,event_type,ts (Unix seconds), CSV or Parquet.
No model code is implemented here.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

ACTION_TO_ID = {"exposure": 1, "launch": 2, "download": 3, "pay": 4}


def load_events(path: str) -> pd.DataFrame:
    if path.endswith((".parquet", ".pq")):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    required = {"user_id", "app_id", "event_type", "ts"}
    if not required.issubset(df.columns):
        raise ValueError(f"缺少字段：{required - set(df.columns)}")
    df = df[["user_id", "app_id", "event_type", "ts"]].copy()
    df["user_id"] = df["user_id"].astype(str)
    df["app_id"] = df["app_id"].astype(str)
    df["event_type"] = df["event_type"].astype(str).str.lower()
    df["ts"] = pd.to_numeric(df["ts"], errors="raise").astype("int64")
    df = df[df.event_type.isin(ACTION_TO_ID)]
    return df.drop_duplicates().sort_values(["user_id", "ts", "app_id", "event_type"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-history", type=int, default=5)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--max-targets-per-user", type=int, default=0)
    parser.add_argument("--pay-target-dedup-hours", type=int, default=24)
    args = parser.parse_args()
    if args.train_ratio <= 0 or args.valid_ratio <= 0 or args.train_ratio + args.valid_ratio >= 1:
        raise ValueError("train/valid 比例必须大于 0，且两者之和小于 1")

    events = load_events(args.input)
    apps = sorted(events.app_id.unique())
    users = sorted(events.user_id.unique())
    app_to_id = {x: i + 1 for i, x in enumerate(apps)}
    user_to_id = {x: i + 1 for i, x in enumerate(users)}
    target_times = sorted(events.loc[events.event_type.isin(["download", "pay"]), "ts"].unique())
    if len(target_times) < 3:
        raise ValueError("目标事件太少，无法做时间切分")
    train_end = int(pd.Series(target_times).quantile(args.train_ratio, interpolation="lower"))
    valid_end = int(pd.Series(target_times).quantile(
        args.train_ratio + args.valid_ratio, interpolation="lower"
    ))

    splits: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    examples = {}
    for user_id, group in events.groupby("user_id", sort=False):
        group = group.reset_index(drop=True)
        item_ids = [app_to_id[x] for x in group.app_id]
        action_ids = [ACTION_TO_ID[x] for x in group.event_type]
        timestamps = group.ts.astype(int).tolist()
        downloaded = set()
        last_pay_target = {}
        user_rows = {"download": [], "pay": []}
        for i, action_name in enumerate(group.event_type):
            app_id = group.app_id.iat[i]
            ts = int(timestamps[i])
            task = None
            if action_name == "download" and app_id not in downloaded:
                task = "download"
            elif action_name == "pay":
                dedup_seconds = args.pay_target_dedup_hours * 3600
                if ts - last_pay_target.get(app_id, -10**18) >= dedup_seconds:
                    task = "pay"
                    last_pay_target[app_id] = ts
            if task is not None and i >= args.min_history:
                split = "train" if ts <= train_end else ("eval" if ts <= valid_end else "test")
                row = {
                    "user_id": user_to_id[user_id],
                    "sequence_item_ids": str(item_ids[: i + 1]),
                    "sequence_ratings": str(action_ids[: i + 1]),
                    "sequence_timestamps": str(timestamps[: i + 1]),
                }
                user_rows[task].append((split, row))
                if task not in examples:
                    examples[task] = {
                        "user_id": user_id,
                        "target": {"app_id": app_id, "event_type": action_name, "ts": ts},
                        "history_length": i,
                        "native_csv_row": row,
                    }
            if action_name == "download":
                downloaded.add(app_id)
        for task in ("download", "pay"):
            rows = user_rows[task]
            if args.max_targets_per_user > 0 and len(rows) > args.max_targets_per_user:
                # 先按时间均匀选目标，再保留 split 信息。
                indices = pd.Series(range(len(rows))).sample(
                    n=args.max_targets_per_user, replace=False, random_state=42
                ).sort_values().tolist()
                rows = [rows[i] for i in indices]
            for split, row in rows:
                splits[(split, task)].append(row)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for task in ("download", "pay"):
        for split in ("train", "eval", "test"):
            rows = splits[(split, task)]
            if not rows:
                raise ValueError(f"{split}_{task} 为空，请调整时间比例或样本条件")
            pd.DataFrame(rows).to_csv(out / f"{split}_{task}.csv", index=False)
            counts[f"{split}_{task}"] = len(rows)
    metadata = {
        "format": "Meta DatasetV2; target is the final event in each row",
        "num_unique_items": len(apps),
        "max_item_id": len(apps),
        "app_to_id": app_to_id,
        "id_to_app": {str(v): k for k, v in app_to_id.items()},
        "user_to_id": user_to_id,
        "id_to_user": {str(v): k for k, v in user_to_id.items()},
        "action_to_id": ACTION_TO_ID,
        "train_end_ts": train_end,
        "valid_end_ts": valid_end,
        "counts": counts,
        "pay_target_dedup_hours": args.pay_target_dedup_hours,
        "download_target": "first download per user/app; repeated downloads remain history only",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "example_samples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    print(f"已写入 {out}")


if __name__ == "__main__":
    main()
