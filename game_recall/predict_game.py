#!/usr/bin/env python3
"""Predict TopK games using Meta's native HSTU encode + CandidateIndex."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from game_recall.model_io import load_native_game_model, resolve_device
from game_recall.native_adapter import ACTION_TO_ID
from game_recall.preprocess_game import load_events
from generative_recommenders.research.data.eval import get_eval_state
from generative_recommenders.research.indexing.utils import get_top_k_module
from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.features import SequentialFeatures


def parse_ts(value: str | None, default: int) -> int:
    if value is None:
        return default
    if value.isdigit():
        return int(value)
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.timestamp())


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--gin-config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--events", required=True)
    p.add_argument("--user-id", required=True)
    p.add_argument("--as-of", default=None)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--device", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--export-items", default=None, help="可选：导出归一化游戏向量 npz")
    args = p.parse_args()
    device = resolve_device(args.device)
    model, metadata, runtime = load_native_game_model(
        args.gin_config, args.checkpoint, args.data_dir, device
    )
    task = runtime["dataset_name"].removeprefix("game-")
    events = load_events(args.events)
    user_events = events[events.user_id == str(args.user_id)]
    if user_events.empty:
        raise ValueError(f"找不到用户 {args.user_id}")
    as_of = parse_ts(args.as_of, int(user_events.ts.max()) + 1)
    history = user_events[user_events.ts < as_of].tail(runtime["max_sequence_length"])
    mapped = [
        (metadata["app_to_id"][r.app_id], ACTION_TO_ID[r.event_type], int(r.ts))
        for r in history.itertuples()
        if r.app_id in metadata["app_to_id"]
    ]
    if not mapped:
        raise ValueError("as_of 之前没有已知游戏行为")

    # 与官方 movielens_seq_features_from_row 相同的右侧 padding 和 target slot。
    n = runtime["max_sequence_length"] + runtime["max_output_length"]
    ids = torch.zeros(1, n, dtype=torch.int64)
    actions = torch.zeros_like(ids)
    timestamps = torch.zeros_like(ids)
    length = len(mapped)
    ids[0, :length] = torch.tensor([x[0] for x in mapped])
    actions[0, :length] = torch.tensor([x[1] for x in mapped])
    timestamps[0, :length] = torch.tensor([x[2] for x in mapped])
    timestamps[0, length] = as_of
    actions[0, length] = ACTION_TO_ID[task]
    features = SequentialFeatures(
        past_lengths=torch.tensor([length], dtype=torch.int64),
        past_ids=ids,
        past_embeddings=None,
        past_payloads={"timestamps": timestamps, "ratings": actions},
    )
    features = SequentialFeatures(
        past_lengths=features.past_lengths.to(device),
        past_ids=features.past_ids.to(device),
        past_embeddings=None,
        past_payloads={k: v.to(device) for k, v in features.past_payloads.items()},
    )
    user_embedding = model.encode(
        past_lengths=features.past_lengths,
        past_ids=features.past_ids,
        past_embeddings=model.get_item_embeddings(features.past_ids),
        past_payloads=features.past_payloads,
    )
    all_item_ids = list(range(1, metadata["max_item_id"] + 1))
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
    invalid_ids = None
    if task == "download":
        downloaded = sorted({
            metadata["app_to_id"][x]
            for x in user_events.loc[
                (user_events.ts < as_of) & (user_events.event_type == "download"), "app_id"
            ]
            if x in metadata["app_to_id"]
        })
        if downloaded:
            invalid_ids = torch.tensor([downloaded], dtype=torch.int64, device=device)
    top_ids, top_scores, _ = eval_state.candidate_index.get_top_k_outputs(
        query_embeddings=user_embedding,
        top_k_module=eval_state.top_k_module,
        k=min(args.top_k, len(all_item_ids)),
        invalid_ids=invalid_ids,
        return_embeddings=False,
    )
    recommendations = [
        {
            "app_id": metadata["id_to_app"][str(int(item))],
            "score": float(score),
        }
        for item, score in zip(top_ids[0].cpu(), top_scores[0].cpu())
        if int(item) > 0
    ]
    result = {
        "user_id": str(args.user_id),
        "task": task,
        "as_of_ts": as_of,
        "history_length": length,
        "recommendations": recommendations,
        "note": "score 是原生 DotProduct 检索分，不是转化概率",
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    if args.export_items:
        item_ids = torch.tensor(all_item_ids, dtype=torch.int64, device=device)
        vectors = sampler.normalize_embeddings(model.get_item_embeddings(item_ids)).cpu().numpy()
        np.savez_compressed(
            args.export_items,
            app_ids=np.array([metadata["id_to_app"][str(i)] for i in all_item_ids]),
            vectors=vectors,
        )


if __name__ == "__main__":
    main()
