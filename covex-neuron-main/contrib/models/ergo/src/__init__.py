# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo (``ErgoForCausalLM``) for vLLM Neuron on Trn2 (contrib model).

Contrib models are not in ``vllm_neuron/model/registry.py``. ``register()`` makes
this one available without changing the plugin:

  1. transformers' ``AutoConfig``: the checkpoint's ``model_type: ergo``.
  2. vLLM's ``ModelRegistry``: the ``ErgoForCausalLM`` architecture.
  3. vLLM Neuron's model list (``vllm_neuron.model.registry.get_models``), so the
     platform and runner treat it like a built-in model.

``pip install -e contrib/models/ergo`` adds a ``vllm.general_plugins`` entry
point, so vLLM calls ``register()`` in every process (``vllm serve`` and
``LLM(...)``).
"""

ARCHS = ("ErgoForCausalLM",)
IMPL = "ergo_neuron.factory:ErgoForCausalLM"
EAGLE3_ARCHS = ("Eagle3ErgoForCausalLM",)
EAGLE3_IMPL = "ergo_neuron.eagle3:Eagle3ErgoForCausalLM"


def _extend_neuron_model_list() -> None:
    from vllm_neuron.model import registry

    if getattr(registry.get_models, "_ergo", False):
        return
    original = registry.get_models

    def get_models():
        from .eagle3 import Eagle3ErgoForCausalLM
        from .factory import ErgoForCausalLM

        all_archs = ARCHS + EAGLE3_ARCHS
        models = [m for m in original() if m[0] not in all_archs]
        return (
            models
            + [(arch, ErgoForCausalLM) for arch in ARCHS]
            + [(arch, Eagle3ErgoForCausalLM) for arch in EAGLE3_ARCHS]
        )

    get_models._ergo = True  # type: ignore[attr-defined]
    registry.get_models = get_models


def register() -> None:
    """Make Ergo available to vLLM Neuron. Safe to call more than once."""
    from vllm import ModelRegistry

    from .config import register_hf_config

    register_hf_config()
    for arch in ARCHS:
        ModelRegistry.register_model(arch, IMPL)
    for arch in EAGLE3_ARCHS:
        ModelRegistry.register_model(arch, EAGLE3_IMPL)
    _extend_neuron_model_list()


__all__ = ["ARCHS", "EAGLE3_ARCHS", "register"]
