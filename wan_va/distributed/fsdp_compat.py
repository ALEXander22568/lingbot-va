# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# 兼容 PyTorch 2.4.x 版本的 FSDP 实现
import gc

import torch

# 检查 PyTorch 版本并使用兼容的导入
torch_version = tuple(map(int, torch.__version__.split('.')[:2]))

# 尝试导入新版本功能，如果失败则使用兼容实现
try:
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
    HAS_FULLY_SHARD = True
except ImportError:
    # 为旧版本提供兼容性
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision as MixedPrecisionPolicy
    except ImportError:
        # 如果连基础FSDP都没有，创建虚拟类
        class MixedPrecisionPolicy:
            def __init__(self, **kwargs):
                pass
    HAS_FULLY_SHARD = False

# 定义 fully_shard 函数
if not HAS_FULLY_SHARD:
    def fully_shard(module, **kwargs):
        """兼容实现：单GPU推理时直接返回原模块"""
        return module

from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper as ptd_checkpoint_wrapper,
)

def apply_ac(model):
    """Apply activation checkpointing to the model."""
    for layer_id, transformer_block in enumerate(model.blocks):
        transformer_block = ptd_checkpoint_wrapper(transformer_block, preserve_rng_state=False)
        model.blocks[layer_id] = transformer_block


def shard_model(model,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32):

    # 检查是否为单GPU模式（推理时常见）
    if not torch.distributed.is_initialized():
        print("⚠️  FSDP 在单GPU推理模式下跳过分片，直接返回模型")
        return model

    # 创建混合精度策略
    if HAS_FULLY_SHARD:
        mp_policy = MixedPrecisionPolicy(
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
            cast_forward_inputs=False,
        )
        fsdp_config = {"mp_policy": mp_policy, "reshard_after_forward": True}

        for block in model.blocks:
            fully_shard(block.attn1, **fsdp_config)
            fully_shard(block.attn2, **fsdp_config)
            fully_shard(block.ffn, **fsdp_config)
            fully_shard(block, **fsdp_config)

        fully_shard(model, **fsdp_config)
    else:
        print("⚠️  FSDP功能不可用，使用兼容模式（适合单GPU推理）")
        # 对于不支持的版本，在单GPU推理时我们可以跳过FSDP

    return model


def free_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()