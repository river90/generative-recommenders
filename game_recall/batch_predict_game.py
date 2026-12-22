#!/usr/bin/env python3
"""Batch predict user TopK games from Scala predict_download.csv."""
from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
from game_recall.model_io import load_native_game_model, resolve_device
from game_recall.native_adapter import ACTION_TO_ID, game_eval_invalid_ids
from generative_recommenders.research.data.eval import get_eval_state
from generative_recommenders.research.indexing.utils import get_top_k_module
from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.features import SequentialFeatures


def parse_sequence(value: Any) -> List[int]:
    if not isinstance(value, str):
        raise ValueError(f"序列字段不是字符串：{value!r}")
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, (list, tuple)):
        raise ValueError(f"序列字段不是列表：{value!r}")
    return [int(x) for x in parsed]


def parse_record(row: Any, max_sequence_length: int) -> Dict[str, Any] | None:
    ids = parse_sequence(row.sequence_item_ids)
    actions = parse_sequence(row.sequence_ratings)
    timestamps = parse_sequence(row.sequence_timestamps)
    if not (len(ids) == len(actions) == len(timestamps)):
        raise ValueError(f"用户 {row.user_id} 的三个序列长度不一致")
    if not ids:
        return None
    # 与训练一致，只保留最近的 MaxSeqLen 条历史；预测行不包含目标。
    ids = ids[-max_sequence_length:]
    actions = actions[-max_sequence_length:]
    timestamps = timestamps[-max_sequence_length:]
    return {
        "user_id": str(row.user_id),
        "ids": ids,
        "actions": actions,
        "timestamps": timestamps,
        "cutoff_ts": int(row.cutoff_ts),
    }


def build_features(
    records: List[Dict[str, Any]],
    task: str,
    runtime: Dict[str, Any],
    device: torch.device,
) -> SequentialFeatures:
    batch_size = len(records)
    n = runtime["max_sequence_length"] + runtime["max_output_length"]
    ids = torch.zeros(batch_size, n, dtype=torch.int64)
    actions = torch.zeros_like(ids)
    timestamps = torch.zeros_like(ids)
    lengths = torch.zeros(batch_size, dtype=torch.int64)

    for row_index, record in enumerate(records):
        history_ids = record["ids"]
        history_actions = record["actions"]
        history_timestamps = record["timestamps"]
        length = len(history_ids)
        lengths[row_index] = length
        ids[row_index, :length] = torch.tensor(history_ids, dtype=torch.int64)
        actions[row_index, :length] = torch.tensor(history_actions, dtype=torch.int64)
        timestamps[row_index, :length] = torch.tensor(
            history_timestamps, dtype=torch.int64
        )
        # 与单用户预测一致，在历史末尾补预测时间和目标动作槽位。
        actions[row_index, length] = ACTION_TO_ID[task]
        timestamps[row_index, length] = record["cutoff_ts"]

    return SequentialFeatures(
        past_lengths=lengths.to(device),
        past_ids=ids.to(device),
        past_embeddings=None,
        past_payloads={
            "timestamps": timestamps.to(device),
            "ratings": actions.to(device),
        },
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--gin-config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Scala 生成的 predict_download.csv")
    parser.add_argument("--output", required=True, help="用户 TopK 结果 CSV")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-users", type=int, default=0, help="调试用；0 表示全部用户")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.top_k <= 0 or args.batch_size <= 0 or args.max_users < 0:
        raise ValueError("top-k、batch-size 必须大于 0，max-users 不能小于 0")

    device = resolve_device(args.device)
    model, metadata, runtime = load_native_game_model(
        args.gin_config, args.checkpoint, args.data_dir, device
    )
    task = runtime["dataset_name"].removeprefix("game-")
    if task not in ACTION_TO_ID:
        raise ValueError(f"不支持的任务：{task}")

    all_item_ids = list(range(1, int(metadata["max_item_id"]) + 1))
    sampler = LocalNegativesSampler(
        num_items=metadata["max_item_id"],
        item_emb=model._embedding_module._item_emb,
        all_item_ids=all_item_ids,
        l2_norm=runtime["item_l2_norm"],
        l2_norm_eps=runtime["l2_norm_eps"],
    ).to(device)
    eval_state = get_eval_state(
        model=model,
        all_item_ids=all_item_ids,
        negatives_sampler=sampler,
        top_k_module_fn=lambda embeddings, item_ids: get_top_k_module(
            "MIPSBruteForceTopK", model, embeddings, item_ids
        ),
        device=device,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen_users = 0
    written_rows = 0
    batch_id = 0
    k = min(args.top_k, len(all_item_ids))

    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file, lineterminator="\n")
        writer.writerow(["user_id", "rank", "item_id", "app_id", "score", "cutoff_ts"])

        for chunk in pd.read_csv(
            args.input,
            dtype={"user_id": str},
            chunksize=args.batch_size,
        ):
            records: List[Dict[str, Any]] = []
            for row in chunk.itertuples(index=False):
                if args.max_users > 0 and seen_users >= args.max_users:
                    break
                seen_users += 1
                record = parse_record(row, runtime["max_sequence_length"])
                if record is not None:
                    records.append(record)

            if records:
                features = build_features(records, task, runtime, device)
                user_embeddings = model.encode(
                    past_lengths=features.past_lengths,
                    past_ids=features.past_ids,
                    past_embeddings=model.get_item_embeddings(features.past_ids),
                    past_payloads=features.past_payloads,
                )
                invalid_ids = game_eval_invalid_ids(
                    runtime["dataset_name"], features
                )
                top_ids, top_scores, _ = eval_state.candidate_index.get_top_k_outputs(
                    query_embeddings=user_embeddings,
                    top_k_module=eval_state.top_k_module,
                    k=k,
                    invalid_ids=invalid_ids,
                    return_embeddings=False,
                )
                top_ids_list = top_ids.cpu().tolist()
                top_scores_list = top_scores.float().cpu().tolist()

                for row_index, record in enumerate(records):
                    rank = 0
                    for item_id, score in zip(
                        top_ids_list[row_index], top_scores_list[row_index]
                    ):
                        item_id = int(item_id)
                        if item_id <= 0:
                            continue
                        app_id = metadata["id_to_app"].get(str(item_id))
                        if app_id is None:
                            continue
                        rank += 1
                        writer.writerow(
                            [
                                record["user_id"],
                                rank,
                                item_id,
                                app_id,
                                float(score),
                                record["cutoff_ts"],
                            ]
                        )
                        written_rows += 1

            batch_id += 1
            output_file.flush()
            if batch_id % 10 == 0:
                print(
                    f"已读取 {seen_users} 个用户，已写入 {written_rows} 条推荐",
                    flush=True,
                )

            if args.max_users > 0 and seen_users >= args.max_users:
                break

    print(
        f"预测完成：用户 {seen_users} 个，推荐 {written_rows} 条，"
        f"输出文件：{output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
