#!/usr/bin/env python3
"""Evaluate a game checkpoint with Meta's native full-corpus MIPS metrics."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from game_recall.model_io import load_native_game_model, resolve_device
from game_recall.native_adapter import (
    game_eval_invalid_ids,
    game_seq_features_from_row,
)
from generative_recommenders.research.data.dataset import DatasetV2
from generative_recommenders.research.data.eval import (
    eval_metrics_v2_from_tensors,
    get_eval_state,
)
from generative_recommenders.research.indexing.utils import get_top_k_module
from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--gin-config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["eval", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None)
    p.add_argument("--output", default=None)
    args = p.parse_args()
    device = resolve_device(args.device)
    model, metadata, runtime = load_native_game_model(
        args.gin_config, args.checkpoint, args.data_dir, device
    )
    task = runtime["dataset_name"].removeprefix("game-")
    dataset = DatasetV2(
        ratings_file=str(Path(args.data_dir) / f"{args.split}_{task}.csv"),
        padding_length=runtime["max_sequence_length"] + 1,
        ignore_last_n=0,
        chronological=True,
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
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
        top_k_module_fn=lambda embeddings, ids: get_top_k_module(
            "MIPSBruteForceTopK", model, embeddings, ids
        ),
        device=device,
    )
    totals = defaultdict(float)
    count = 0
    for row in loader:
        features, target_ids, _ = game_seq_features_from_row(
            row, device, runtime["max_output_length"]
        )
        metrics = eval_metrics_v2_from_tensors(
            eval_state=eval_state,
            model=model,
            seq_features=features,
            target_ids=target_ids,
            target_ratings=None,
            invalid_ids=game_eval_invalid_ids(runtime["dataset_name"], features),
            filter_invalid_ids=(task == "download"),
            user_max_batch_size=args.batch_size,
        )
        batch_n = target_ids.size(0)
        for key, values in metrics.items():
            totals[key] += float(values.float().sum().cpu())
        count += batch_n
    result = {
        "task": task,
        "split": args.split,
        "num_samples": count,
        "metrics": {k: v / count for k, v in totals.items()},
        "filter_policy": "history downloads only" if task == "download" else "no history filtering",
        "checkpoint_epoch": runtime["checkpoint_epoch"],
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
