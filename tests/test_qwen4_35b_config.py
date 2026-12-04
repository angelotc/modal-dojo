import json

import pytest

from modal_dojo import DojoConfigError, MilesRecipe, Qwen4_35B, Qwen4_35B_Miles_Recipe
from modal_dojo.common.models.validation import _ValidationConfig
from modal_dojo.frameworks.miles.modal_helpers.utils import (
    build_train_cmd,
    get_checkpoint_conversion_policy,
)
from scripts.validation_backends.miles import build_miles_validation


def test_qwen4_uses_upstream_miles_args_for_training_and_conversion() -> None:
    config = _ValidationConfig.find("Qwen/Qwen4-35B-A3B")
    model = config.model_config()
    recipe, dataset = build_miles_validation(model, 1)

    assert isinstance(model, Qwen4_35B)
    assert recipe.model_config_class is Qwen4_35B
    assert isinstance(MilesRecipe.get_base_recipe(model), Qwen4_35B_Miles_Recipe)
    assert dataset.hf_repo == "zhuzilin/dapo-math-17k"
    assert recipe.rm_type == "math"
    assert recipe.gpu_type == "H200"
    assert recipe.colocate
    assert recipe.actor_num_gpus_per_node == 4
    assert recipe.rollout_num_gpus_per_engine == recipe.sglang_ep_size == 2

    cmd = build_train_cmd(recipe, "/root/miles", model=model)
    assert "model_args_utils.py qwen4-35B-A3B" in cmd
    args = recipe.cli_args(model=model)
    assert args[args.index("--model-name") + 1] == "qwen4_exp"
    assert json.loads(args[args.index("--apply-chat-template-kwargs") + 1]) == {
        "enable_thinking": True
    }
    assert "--use-rollout-routing-replay" in args
    assert "--optimizer-cpu-offload" in args

    nodes, ranks, convert_args = get_checkpoint_conversion_policy(recipe, model)
    assert (nodes, ranks) == (1, 2)
    assert "--tensor-model-parallel-size 2" in convert_args
    assert "--pipeline-model-parallel-size 1" in convert_args


def test_qwen4_recipe_rejects_sft() -> None:
    with pytest.raises(DojoConfigError, match="supports policy training only"):
        Qwen4_35B_Miles_Recipe(loss_type="sft_loss").cli_args(model=Qwen4_35B())


def test_qwen4_parses_prefilled_thinking_and_xml_calls() -> None:
    parsed = Qwen4_35B().parse_response(
        "Check the date.</think>I'll look it up.\n"
        "<tool_call>\n<function=search>\n"
        "<parameter=query>\n  release date  \n</parameter>\n"
        "<parameter=limit>\n2\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>trailing turn"
    )

    assert parsed.thinking == "Check the date."
    assert parsed.content == "I'll look it up."
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "search"
    assert parsed.tool_calls[0].arguments == {"query": "  release date  ", "limit": 2}
