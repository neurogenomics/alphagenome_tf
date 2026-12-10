from __future__ import annotations

import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
BACKBONE_MODULES = {"SequenceEncoder", "TransformerTower", "OutputEmbedder"}


@pytest.mark.parametrize(
    "relative_path",
    [
        "alphagenome_tf/finetune/custom_model_local.py",
        "alphagenome_tf/vep/base.py",
    ],
)
def test_direct_backbone_calls_explicitly_use_inference_mode(
    relative_path: str,
) -> None:
    tree = ast.parse((ROOT / relative_path).read_text())
    direct_calls = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Call):
            continue
        constructor = node.func.func
        if (
            isinstance(constructor, ast.Attribute)
            and constructor.attr in BACKBONE_MODULES
        ):
            direct_calls.append(node)

    assert direct_calls
    for call in direct_calls:
        is_training = next(
            (keyword.value for keyword in call.keywords if keyword.arg == "is_training"),
            None,
        )
        assert isinstance(is_training, ast.Constant)
        assert is_training.value is False
