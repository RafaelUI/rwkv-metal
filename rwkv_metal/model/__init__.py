"""
rwkv_metal.model
================
RWKV-7 "Goose" architectures on MLX.

Two architectures, deliberately separate:

    RWKV7       - simplified model (LayerNorm ln_x, low-rank size 64, no w0).
                  Pair with init_weights(); kept for checkpoints trained
                  before 15.11 (PretrainConfig(arch="simple")).

    RWKV7X070   - exact x070 architecture: loads OFFICIAL weights
                  (load_pretrained()) and, since 15.11, is what pretrain()
                  trains by default, initialised by init_x070() (the official
                  x070 initialisation, bit-identical to SwiftRWKV X070Init).

Both expose the same LoRA target names (tmix.{r,k,v,o}_proj), so the LoRA engine
works with either.

Loading official weights:
    from rwkv_metal.model import load_pretrained
    model, cfg = load_pretrained("weights/RWKV-x070-World-1.5B.pth")
"""
from .rwkv7 import (
    RWKV7,
    init_weights,
    RWKVBlock,
    RWKV_Tmix_x070,
    RWKV_CMix_x070,
    l2_norm,
)
from .rwkv7_x070 import RWKV7X070, lora_ranks
from .x070_init import init_x070, x070_init_weights
from .state import RWKVState, build_mask, gather_last
from .initial_state import (
    InitialState, attach_state, detach_state, attached_state, prepare_state_tuning,
    fold_prompt, base_fingerprint, save_state, load_state, StateBaseMismatch,
)
from .convert import load_pretrained, save_converted, load_pth, convert
from .external import load_local_rwkv7, load_local_tokenizer

__all__ = [
    # from-scratch
    "RWKV7",
    "init_weights",
    "RWKVBlock",
    "RWKV_Tmix_x070",
    "RWKV_CMix_x070",
    "l2_norm",
    # official weights
    "RWKV7X070",
    "lora_ranks",
    "init_x070",
    "x070_init_weights",
    # рекуррентное состояние (реранкер, кэш документов, инференс)
    "RWKVState",
    "build_mask",
    "gather_last",
    # начальное состояние: state-tuning, свёрнутый промпт, файл
    "InitialState", "attach_state", "detach_state", "attached_state",
    "prepare_state_tuning", "fold_prompt", "base_fingerprint", "save_state",
    "load_state", "StateBaseMismatch",
    "load_pretrained",
    "save_converted",
    "load_pth",
    "convert",
    # внешние from-scratch чекпоинты (config.json + model.safetensors)
    "load_local_rwkv7",
    "load_local_tokenizer",
]
