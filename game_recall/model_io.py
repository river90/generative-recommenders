"""Build Meta's native HSTU from a Gin config and restore its DDP checkpoint."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import gin
import torch
import fbgemm_gpu
from game_recall.native_adapter import GameActionInputFeaturesPreprocessor, game_metadata
from generative_recommenders.research.modeling.sequential.embedding_modules import (
    LocalEmbeddingModule,
)
from generative_recommenders.research.modeling.sequential.encoder_utils import (
    get_sequential_encoder,
)
from generative_recommenders.research.modeling.sequential.output_postprocessors import (
    L2NormEmbeddingPostprocessor,
    LayerNormEmbeddingPostprocessor,
)
from generative_recommenders.research.modeling.similarity_utils import (
    get_similarity_function,
)
# Importing registers train_fn and its Gin parameters without starting training.
import generative_recommenders.research.trainer.train  # noqa: F401


def q(name: str) -> Any:
    return gin.query_parameter(name)


def load_native_game_model(
    gin_config: str,
    checkpoint_path: str,
    data_dir: str,
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict[str, Any], Dict[str, Any]]:
    gin.clear_config()
    gin.parse_config_file(gin_config)
    metadata = game_metadata(data_dir)
    item_dim = q("train_fn.item_embedding_dim")
    max_seq_len = q("train_fn.max_sequence_length")
    output_len = q("train_fn.gr_output_length") + 1
    embedding_module = LocalEmbeddingModule(
        num_items=metadata["max_item_id"], item_embedding_dim=item_dim
    )
    interaction_module, _ = get_similarity_function(
        module_type=q("train_fn.interaction_module_type"),
        query_embedding_dim=item_dim,
        item_embedding_dim=item_dim,
    )
    norm = q("train_fn.user_embedding_norm")
    output_postproc = (
        L2NormEmbeddingPostprocessor(item_dim, eps=q("train_fn.l2_norm_eps"))
        if norm == "l2_norm"
        else LayerNormEmbeddingPostprocessor(item_dim, eps=q("train_fn.l2_norm_eps"))
    )
    input_preproc = GameActionInputFeaturesPreprocessor(
        max_sequence_len=max_seq_len + output_len,
        embedding_dim=item_dim,
        dropout_rate=q("train_fn.dropout_rate"),
    )
    model = get_sequential_encoder(
        module_type=q("train_fn.main_module"),
        max_sequence_length=max_seq_len,
        max_output_length=output_len,
        embedding_module=embedding_module,
        interaction_module=interaction_module,
        input_preproc_module=input_preproc,
        output_postproc_module=output_postproc,
        verbose=False,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    # 官方 train_fn 保存的是 DDP state dict，键前缀为 module.。
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device).eval()
    runtime = {
        "dataset_name": q("train_fn.dataset_name"),
        "max_sequence_length": max_seq_len,
        "max_output_length": output_len,
        "temperature": q("train_fn.temperature"),
        "item_l2_norm": q("train_fn.item_l2_norm"),
        "l2_norm_eps": q("train_fn.l2_norm_eps"),
        "checkpoint_epoch": checkpoint.get("epoch"),
    }
    return model, metadata, runtime


def resolve_device(value: str | None) -> torch.device:
    if value:
        return torch.device(value)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
