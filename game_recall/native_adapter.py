# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0.
"""Minimal game-specific adapters; HSTU/loss/top-k remain Meta's native modules."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from generative_recommenders.research.data.dataset import DatasetV2
from generative_recommenders.research.data.reco_dataset import RecoDataset
from generative_recommenders.research.modeling.sequential.features import (
    SequentialFeatures,
    movielens_seq_features_from_row,
)
from generative_recommenders.research.modeling.sequential.input_features_preprocessors import (
    InputFeaturesPreprocessorModule,
    LearnablePositionalEmbeddingInputFeaturesPreprocessor,
)

GAME_DATASETS = {"game-download": "download", "game-pay": "pay"}
ACTION_TO_ID = {"exposure": 1, "launch": 2, "download": 3, "pay": 4}


def is_game_dataset(dataset_name: str) -> bool:
    return dataset_name in GAME_DATASETS


def target_action_id(dataset_name: str) -> int:
    return ACTION_TO_ID[GAME_DATASETS[dataset_name]]


def game_metadata(data_dir: Optional[str] = None) -> Dict:
    root = Path(data_dir or os.environ.get("GAME_DATA_DIR", ""))
    if not root.is_dir():
        raise ValueError("请设置 GAME_DATA_DIR 为 preprocess_game.py 的输出目录")
    return json.loads((root / "metadata.json").read_text(encoding="utf-8"))


def get_game_reco_dataset(
    dataset_name: str,
    max_sequence_length: int,
    chronological: bool = True,
    positional_sampling_ratio: float = 1.0,
) -> RecoDataset:
    """Return native DatasetV2 objects backed by game target-prefix CSV files."""
    if not is_game_dataset(dataset_name):
        raise ValueError(dataset_name)
    if not chronological:
        raise ValueError("游戏因果样本必须使用 chronological=True")
    metadata = game_metadata()
    root = Path(os.environ["GAME_DATA_DIR"])
    task = GAME_DATASETS[dataset_name]
    # 每行最后一个事件已经是对应目标，因此不能像 MovieLens 一样再 ignore_last_n=1。
    train_dataset = DatasetV2(
        ratings_file=str(root / f"train_{task}.csv"),
        padding_length=max_sequence_length + 1,
        ignore_last_n=0,
        chronological=True,
        sample_ratio=positional_sampling_ratio,
    )
    eval_dataset = DatasetV2(
        ratings_file=str(root / f"eval_{task}.csv"),
        padding_length=max_sequence_length + 1,
        ignore_last_n=0,
        chronological=True,
        sample_ratio=1.0,
    )
    return RecoDataset(
        max_sequence_length=max_sequence_length,
        num_unique_items=metadata["num_unique_items"],
        max_item_id=metadata["max_item_id"],
        all_item_ids=list(range(1, metadata["max_item_id"] + 1)),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )


class GameActionInputFeaturesPreprocessor(InputFeaturesPreprocessorModule):
    """Add action embeddings around Meta's native positional preprocessor.

    `ratings` is reused as the action-id payload: exposure=1, launch=2,
    download=3, pay=4. Only feature composition lives here; HSTU is untouched.
    """

    def __init__(self, max_sequence_len: int, embedding_dim: int, dropout_rate: float):
        super().__init__()
        self._native_positional = LearnablePositionalEmbeddingInputFeaturesPreprocessor(
            max_sequence_len=max_sequence_len,
            embedding_dim=embedding_dim,
            dropout_rate=dropout_rate,
        )
        self._action_emb = torch.nn.Embedding(
            len(ACTION_TO_ID) + 1, embedding_dim, padding_idx=0
        )

    def debug_str(self) -> str:
        return "game_item_plus_action"

    def forward(
        self,
        past_lengths: torch.Tensor,
        past_ids: torch.Tensor,
        past_embeddings: torch.Tensor,
        past_payloads: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        past_lengths, embeddings, valid_mask = self._native_positional(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=past_embeddings,
            past_payloads=past_payloads,
        )
        embeddings = embeddings + self._action_emb(past_payloads["ratings"].long())
        embeddings = embeddings * valid_mask
        return past_lengths, embeddings, valid_mask


def game_seq_features_from_row(
    row: Dict[str, torch.Tensor], device: int, max_output_length: int
) -> Tuple[SequentialFeatures, torch.Tensor, torch.Tensor]:
    """Reuse Meta's row conversion and additionally propagate the target action."""
    features, target_ids, target_actions = movielens_seq_features_from_row(
        row=row, device=device, max_output_length=max_output_length
    )
    # 官方函数只补了 target timestamp；游戏动作监督还需要 target action。
    features.past_payloads["ratings"].scatter_(
        dim=1,
        index=features.past_lengths.view(-1, 1),
        src=target_actions.view(-1, 1),
    )
    return features, target_ids, target_actions


def game_eval_invalid_ids(
    dataset_name: str, seq_features: SequentialFeatures
) -> Optional[torch.Tensor]:
    """Download filters prior downloads; pay allows repeat-purchase candidates."""
    if GAME_DATASETS[dataset_name] != "download":
        return None
    return torch.where(
        seq_features.past_payloads["ratings"] == ACTION_TO_ID["download"],
        seq_features.past_ids,
        torch.zeros_like(seq_features.past_ids),
    )
