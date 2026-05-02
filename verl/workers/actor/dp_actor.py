# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
单进程 Actor 实现

这是 PPO 训练中 Actor（策略网络）的核心实现，支持：
- FSDP（Fully Sharded Data Parallel）数据并行
- Ulysses 序列并行
- Remove Padding 优化（去除 padding token 提高计算效率）
- Fused Kernels 融合内核加速
- Prefix Grouper 共享前缀优化

主要职责：
1. compute_log_prob: 计算给定响应的对数概率（用于 PPO 重要性采样）
2. update_policy: 执行 PPO 策略更新（计算 loss + 反向传播 + 优化器步骤）
"""

import logging
import os

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.import_utils import deprecated
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_dtypes import PrecisionType
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outputs_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.config import ActorConfig

__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@deprecated("legacy worker implementation is deprecated and will be removed in v0.8.0")
class DataParallelPPOActor(BasePPOActor):
    """FSDP 数据并行 PPO Actor 或 Reference Worker

    继承自 BasePPOActor，实现 PPO 算法中的策略网络部分。

    两种角色：
    - Actor: 有优化器，执行策略更新
    - Reference (Ref): 无优化器，作为参考策略用于 KL 约束

    关键优化技术：
    - use_remove_padding: 去除 padding token，使用 flash_attn_varlen 提高效率
    - use_ulysses_sp: Ulysses 序列并行，将长序列切分到多个 GPU
    - use_fused_kernels: 融合内核，将 log_prob 计算融入模型前向
    - use_prefix_grouper: 共享前缀优化，合并相同 prompt 的计算

    Args:
        config (ActorConfig): Actor 配置
        actor_module (nn.Module): Actor 或 reference 模型
        actor_optimizer (torch.optim.Optimizer, optional): Actor 优化器。None 表示 Reference 模式
    """

    def __init__(self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """初始化 Actor。当 optimizer 为 None 时，作为 Reference Policy 使用（不更新参数）"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        role = "Ref" if actor_optimizer is None else "Actor"

        # Remove Padding: 去除 padding token，减少无效计算
        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_remove_padding={self.use_remove_padding}")
        # Fused Kernels: 将 log_prob/entropy 计算融合到模型前向中
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_fused_kernels={self.use_fused_kernels}")

        # Ulysses 序列并行：将长序列切分到多个 GPU 并行计算
        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        # 动态 batch size：根据 token 数量动态调整 batch
        self.use_dynamic_bsz = self.config.get("use_dynamic_bsz", False)

        # Prefix Grouper: 合并相同 prompt 的计算
        self.use_prefix_grouper = self.config.get("use_prefix_grouper", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_prefix_grouper={self.use_prefix_grouper}")

        # 熵计算函数：可选择是否使用 chunking 减少显存峰值
        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        # 使用 torch.compile 加速熵计算
        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  # 默认启用 torch compile
            else entropy_from_logits
        )
        self.device_name = get_device_name()
        # 参数精度：支持 bf16/fp32，fp16 需要使用 GradScaler
        """
        为什么需要 GradScaler？

FP16 数值范围问题：
┌─────────────────────────────────────────────────────────────┐
│  FP16 最小正数: ~6e-8  (太小的梯度会变成 0 → 梯度消失)        │
│  FP16 最大数:   ~65504 (太大的值会变成 inf → 梯度爆炸)        │
└─────────────────────────────────────────────────────────────┘

解决方案：梯度缩放
┌──────────┐    × scale_factor    ┌──────────┐    反向传播    ┌──────────┐
│ 小梯度    │ ─────────────────►  │ 放大后    │ ────────────►  │ 正常更新  │
│ ~1e-8    │    (如 2^16)         │ ~0.06    │               │          │
└──────────┘                      └──────────┘               └──────────┘
代码解析

if self.param_dtype == torch.float16:
    # 仅在 fp16 训练时启用，bf16/fp32 不需要（数值范围更大）
    from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

    # growth_interval=400: 连续 400 次更新无溢出时，将 scale_factor 翻倍
    self.scaler = ShardedGradScaler(growth_interval=400)
ShardedGradScaler vs GradScaler
类	用途
torch.cuda.amp.GradScaler	单卡训练
ShardedGradScaler	FSDP 分布式训练（本代码使用）
实际使用流程

# 反向传播时
self.scaler.scale(loss).backward()   # 1. 缩放 loss → 放大梯度

# 优化器步骤时
self.scaler.unscale_(optimizer)      # 2. 还原梯度真实值
self.scaler.step(optimizer)          # 3. 如果梯度正常则更新，否则跳过
self.scaler.update()                 # 4. 动态调整 scale_factor
        """
        self.param_dtype = PrecisionType.to_dtype(self.config.fsdp_config.get("dtype", "bfloat16"))
        if self.param_dtype == torch.float16:
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

            self.scaler = ShardedGradScaler(growth_interval=400)
        else:
            self.scaler = None

        # 计算 sum_pi_squared（用于 optimal_token_baseline）
        # 仅在配置启用时初始化
        if self.config.get("calculate_sum_pi_squared", False):
            self.calculate_sum_pi_squared_from_logits = (
                torch.compile(verl_F.calculate_sum_pi_squared_from_logits, dynamic=True)
                if self.config.get("use_torch_compile", True)
                else verl_F.calculate_sum_pi_squared_from_logits
            )
            assert not (self.use_fused_kernels or self.use_prefix_grouper), (
                "calculate_sum_pi_squared 当前不支持 "
                f"{self.use_fused_kernels=} 或 {self.use_prefix_grouper=}"
            )

    def _forward_micro_batch(
        self, micro_batch: dict[str, torch.Tensor], temperature: float, calculate_entropy: bool = False
    ) -> dict[str, torch.Tensor]:
        """执行单个微批次的前向传播，计算 log_prob 和可选的 entropy

        这是 Actor 的核心计算逻辑，支持多种优化路径：
        1. Prefix Grouper 路径：共享前缀优化
        2. Remove Padding 路径：去除 padding 提高效率
        3. 标准路径：常规前向传播

        Args:
            micro_batch: 包含 input_ids, attention_mask, position_ids, responses 等
            temperature: 温度系数，用于缩放 logits
            calculate_entropy: 是否计算熵（用于熵奖励）

        Returns:
            dict[str, torch.Tensor]:
                log_probs: (bs, response_len) 响应 token 的对数概率
                entropys: (bs, response_len) 如果 calculate_entropy=True
                sum_pi_squared: (bs, response_len) 如果配置启用
        """
        calculate_sum_pi_squared = self.config.get("calculate_sum_pi_squared", False)
        sum_pi_squared_checkpointing = self.config.get("sum_pi_squared_checkpointing", False)

        # PrefixGrouper 路径：共享前缀优化
        # 当多个样本有相同 prompt 时，合并计算以提高效率
        if self.use_prefix_grouper:
            can_use_pg = (
                not self.use_remove_padding
                and not self.use_ulysses_sp
                and not self.use_fused_kernels
                and not self.use_dynamic_bsz
            )
            if can_use_pg and "response_mask" in micro_batch and "uid" in micro_batch:
                from verl.trainer.ppo.prefix_grouper_utils import forward_micro_batch_with_prefix_grouper

                return forward_micro_batch_with_prefix_grouper(
                    micro_batch=micro_batch,
                    model=self.actor_module,
                    temperature=temperature,
                    calculate_entropy=calculate_entropy,
                    device_name=self.device_name,
                    param_dtype=self.param_dtype,
                    use_chunking_entropy=self.config.get("entropy_from_logits_with_chunking", False),
                )

        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])

        # 使用自动混合精度进行前向传播
        with torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            # Qwen2VL 使用 M-RoPE，position_ids 形状为 (4, bsz, seqlen)
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                # ====== Remove Padding 路径 ======
                # 去除 padding token，使用 flash_attn_varlen 提高计算效率
                # 适用于变长序列场景，避免 padding token 浪费算力

                # 去除 padding，获取非 padding token 的索引和累积序列长度

                
                """
                返回值	形状	含义
input_ids_rmpad	(total_nnz, 1)	去除 padding 后的 token（只有有效 token）
indices	(total_nnz,)	每个 token 在原始 batch 中的位置索引（用于后续恢复）
cu_seqlens	(batch+1,)	累积序列长度，如 [0, 3, 8, 10, 14]，用于 flash_attn_varlen
transpose 的作用

# unpad_input 返回形状为 (total_nnz, 1)
input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

# 转置后变成 (1, total_nnz)，方便后续添加序列维度
# 例如用于:
#   - 模型输入期望 [seq_len, batch] 或 [batch, seq_len]
#   - 与 position_ids 对齐
为什么这样做？

传统方式（带 padding）：
┌─────────────────────────────────────────────────────────────┐
│  计算量 = batch_size × max_seq_len                           │
│  大量计算浪费在 padding token 上                               │
│  例如：4 × 8 = 32 次前向计算（实际上只有 14 个有效 token）     │
└─────────────────────────────────────────────────────────────┘

Remove Padding 方式：
┌─────────────────────────────────────────────────────────────┐
│  计算量 = total_nnz（有效 token 总数）                        │
│  使用 flash_attn_varlen 高效处理变长序列                      │
│  例如：只需要 14 次前向计算（节省 56%）                       │
└─────────────────────────────────────────────────────────────┘
cu_seqlens 的作用（累积序列长度）

cu_seqlens = [0, 3, 8, 10, 14]
#             │  │  │   │   │
#             │  │  │   │   └─ 样本4结束位置
#             │  │  │   └───── 样本3+4结束位置（10）
#             │  │  └───────── 样本2-4结束位置（8）
#             │  └──────────── 样本1-4结束位置（3）
#             └─────────────── 起始位置（0）

# flash_attn_varlen 用这个知道每个序列的起止位置
# 样本0: token[0:3]   → A, B, C
# 样本1: token[3:8]   → D, E, F, G, H
# 样本2: token[8:10]  → I, J
# 样本3: token[10:14] → K, L, M, N
后续如何恢复？
计算完成后，用 pad_input 将结果恢复为原始形状：


full_log_probs = pad_input(
    hidden_states=log_probs.unsqueeze(-1),  # (total_nnz, 1)
    indices=indices,                          # 位置索引
    batch=batch_size,                         # 原始 batch_size
    seqlen=seqlen,                            # 原始序列长度
)  # 输出: (batch_size, seqlen, 1)


indices — 每个 token 在原始展平布局中的位置

原始输入 (batch=3, seqlen=6):
┌───┬───┬───┬───┬───┬───┐
│ A │ B │ C │PAD│PAD│PAD│   样本0: 有效3个
├───┼───┼───┼───┼───┼───┤
│ D │ E │ F │ G │PAD│PAD│   样本1: 有效4个
├───┼───┼───┼───┼───┼───┤
│ H │ I │PAD│PAD│PAD│PAD│   样本2: 有效2个

原始展平索引:  0   1   2   6   7   8   9  12  13
               A   B   C   D   E   F   G   H   I
cu_seqlens — 每个序列在展平后的一维数组中的起止边界：
cu_seqlens = [0, 3, 7, 9]
              │  │  │  └── 样本2结束位置
              │  │  └───── 样本1结束位置
              │  └──────── 样本0结束位置
              └─────────── 起始位置



unpad_input
    │
    ├── indices ──────► pad_input()      恢复原始形状
    │
    └── cu_seqlens ──► flash_attn_varlen()  变长注意力计算
                         "同一序列内的 token 才能互相关注"
                
                """
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # 对齐 position_ids 以正确应用旋转位置编码 (RoPE)
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                # 处理全零 attention_mask 的边界情况
                is_mask_all_zero = attention_mask.sum() == 0
                if is_mask_all_zero:
                    input_ids_rmpad = torch.zeros(
                        (1, self.ulysses_sequence_parallel_size),
                        device=input_ids.device,
                        dtype=input_ids.dtype,
                    )
                    if position_ids.dim() == 3:
                        position_ids_rmpad = torch.zeros(
                            (position_ids.shape[0], 1, self.ulysses_sequence_parallel_size),
                            device=position_ids.device,
                            dtype=position_ids.dtype,
                        )
                    else:
                        position_ids_rmpad = torch.zeros(
                            (1, self.ulysses_sequence_parallel_size),
                            device=position_ids.device,
                            dtype=position_ids.dtype,
                        )

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                # 用于计算 log_prob：将 input_ids 向左滚动一位
                # 这样第 i 个位置的 logits 可以预测第 i+1 个 token
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # ====== Ulysses 序列并行处理 ======
                # 将序列切分到多个 GPU 进行并行计算
                if self.use_ulysses_sp:
                    is_vlm_model = hasattr(
                        getattr(self.actor_module, "module", self.actor_module).config, "vision_config"
                    )
                    if is_vlm_model:
                        # VLM 模型：在 embedding 后切片
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        # 语言模型：立即切分输入
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # 构建额外参数
                extra_args = {}
                if self.use_fused_kernels:
                    # Fused kernels：在模型内部计算 log_prob
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                # ====== 模型前向传播 ======
                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,  # 使用 flash_attn_varlen 不需要 attention_mask
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,  # 不使用 KV cache，因为只做单次前向
                    **extra_args,
                )

                if self.use_fused_kernels:
                    # Fused Kernels 路径：模型内部已计算好 log_prob 和 entropy
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    # ====== 标准路径：从 logits 计算 log_prob 和 entropy ======
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)  # 温度缩放：除以温度系数

                    # 计算对数概率
                    # inplace_backward=True 时修改 logits 原地计算以节省显存
                    # 但计算 entropy 需要 logits 不被修改，所以此时设为 False
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # 计算熵（可选）用于 熵奖励，鼓励策略探索，防止策略过早收敛到次优解。高熵，模型不确定，愿意探索
                    """
                    监控熵可以帮助诊断训练：

熵持续下降 → 策略在收敛（正常）
熵降得太快 → 可能过拟合，考虑增大 entropy_coeff
熵持续很低 → 策略可能过于贪婪，输出单一
                    """
                    if calculate_entropy:
                        entropy_rmpad = (
                            self.compute_entropy_from_logits(logits_rmpad)
                            if not self.config.entropy_checkpointing  # 不使用 gradient checkpointing
                            else torch.utils.checkpoint.checkpoint(self.compute_entropy_from_logits, logits_rmpad)
                        )

                    # 计算 sum_pi_squared（可选，用于 optimal_token_baseline）
                    if calculate_sum_pi_squared:
                        sum_pi_squared_rmpad = (
                            self.calculate_sum_pi_squared_from_logits(logits_rmpad)
                            if not sum_pi_squared_checkpointing
                            else torch.utils.checkpoint.checkpoint(
                                self.calculate_sum_pi_squared_from_logits, logits_rmpad
                            )
                        )

                # ====== Ulysses 序列并行：收集各 GPU 的计算结果 ======
                if self.use_ulysses_sp:
                    log_probs = gather_outputs_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                    if calculate_sum_pi_squared:
                        sum_pi_squared_rmpad = gather_outputs_and_unpad(
                            sum_pi_squared_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )

                # 处理全零 attention_mask 的边界情况
                if is_mask_all_zero:
                    log_probs = log_probs[:0]
                    if calculate_entropy:
                        entropy_rmpad = entropy_rmpad[:0]

                # ====== 将 remove_padding 的结果恢复为原始形状 (bsz, seqlen) ======
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                if calculate_sum_pi_squared:
                    full_sum_pi_squared = pad_input(
                        hidden_states=sum_pi_squared_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # 只返回 response 部分（去掉 prompt）
                # 切片 [-response_length-1:-1] 是因为 log_prob 是预测下一个 token
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                if calculate_sum_pi_squared:
                    # (bsz, response_length)
                    sum_pi_squared = full_sum_pi_squared.squeeze(-1)[:, -response_length - 1 : -1]
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                # ====== 标准路径：不使用 remove padding ======
                # 直接使用带 padding 的输入进行前向传播
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,  # 不使用 KV cache
                    **extra_args,
                )

                if self.use_fused_kernels:
                    # Fused Kernels 路径：直接取 response 部分的 log_prob 和 entropy
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    # 标准路径：从 logits 手动计算
                    logits = output.logits

                    logits.div_(temperature)  # 温度缩放
                    # 只取 response 部分的 logits
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            # 使用 gradient checkpointing 节省显存
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)
                    # 计算 sum_pi_squared（可选，用于 optimal_token_baseline）
                    if calculate_sum_pi_squared:
                        sum_pi_squared = (
                            self.calculate_sum_pi_squared_from_logits(logits)
                            if not sum_pi_squared_checkpointing
                            else torch.utils.checkpoint.checkpoint(self.calculate_sum_pi_squared_from_logits, logits)
                        )

            outputs = {"log_probs": log_probs}
            if calculate_entropy:
                outputs["entropys"] = entropy
            if calculate_sum_pi_squared:
                outputs["sum_pi_squared"] = sum_pi_squared
            return outputs

    def _optimizer_step(self):
        """执行优化器步骤：梯度裁剪 + 参数更新

        处理流程：
        1. 如果使用 fp16，先 unscale 梯度
        2. 根据模型类型选择对应的梯度裁剪方法
        3. 如果梯度非有限（NaN/Inf），跳过本次更新
        4. 执行优化器步骤
        5. 如果启用 QAT（量化感知训练），清空权重缩放缓存
        """
        assert self.config.grad_clip is not None
        if self.scaler is not None:
            self.scaler.unscale_(self.actor_optimizer)

        # 根据 FSDP 版本选择不同的梯度裁剪方法
        if isinstance(self.actor_module, FSDP):
            # FSDP v1
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            # FSDP v2
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            # 非 FSDP 模型
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        # FSDP2 的 grad_norm 是 DTensor，需要转为完整张量
        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        # 执行参数更新
        if self.scaler is not None:
            # fp16 使用 GradScaler 进行混合精度训练
            self.scaler.step(self.actor_optimizer)
            self.scaler.update()
        else:
            if not torch.isfinite(grad_norm):
                # 梯度非有限（NaN/Inf），跳过更新并清零梯度
                print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
                self.actor_optimizer.zero_grad()
            else:
                self.actor_optimizer.step()

        # QAT（量化感知训练）：权重已更新，清空缓存的权重缩放
        if getattr(self.actor_module, "_qat_fuse_enabled", False):
            from verl.utils.qat import invalidate_all_scales

            invalidate_all_scales(self.actor_module)

        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy: bool = False) -> dict[str, torch.Tensor]:
        """计算给定响应的对数概率（推理模式，不更新参数）

        这是 PPO 训练中的关键步骤之一：
        1. 在 rollout 生成响应后，需要重新计算当前策略下各 token 的 log_prob
        2. 用于后续 PPO 更新中的重要性采样比 r(θ) = π_θ(a|s) / π_θ_old(a|s)

        处理流程：
        1. 将数据切分为微批次
        2. 逐批前向传播计算 log_prob
        3. 拼接所有微批次的结果

        Args:
            data (DataProto): 包含以下键的数据
                input_ids: [batch_size, sequence_length]，prompt + response 拼接
                attention_mask: [batch_size, sequence_length]
                position_ids: [batch_size, sequence_length]
                responses: [batch_size, response_length]
            calculate_entropy (bool): 是否同时计算熵

        Returns:
            dict[str, torch.Tensor]:
                log_probs: [batch_size, response_length]
                entropys: [batch_size, response_length]（可选）
                sum_pi_squared: [batch_size, response_length]（可选）
        """
        calculate_sum_pi_squared = self.config.get("calculate_sum_pi_squared", False)

        # 切换到评估模式（不使用 dropout 等）
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # 温度系数必须在 meta_info 中，避免静默错误
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        pad_token_id = data.meta_info.get("pad_token_id", 0)
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # 选择需要的键
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
        if self.use_prefix_grouper:
            select_keys += [k for k in ["prompts", "response_mask"] if k in data.batch]
            if "uid" in data.non_tensor_batch:
                non_tensor_select_keys.append("uid")

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        # 根据是否使用动态 batch size 进行切分
        if use_dynamic_bsz:
            # 动态 batch：根据 token 数量动态调整
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(
                data, max_token_len=max_token_len, dp_group=torch.distributed.group.WORLD
            )
        else:
            # 固定 batch size
            micro_batches = data.split(micro_batch_size)

        # 逐个微批次计算
        log_probs_lst = []
        entropy_lst = []
        sum_pi_squared_lst = []
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch, "pad_token_id": pad_token_id}
            with torch.no_grad():  # 推理模式，不计算梯度
                outputs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(outputs["log_probs"])
            if calculate_entropy:
                entropy_lst.append(outputs["entropys"])
            if calculate_sum_pi_squared:
                sum_pi_squared_lst.append(outputs["sum_pi_squared"])

        # 拼接所有微批次的结果
        log_probs = torch.concat(log_probs_lst, dim=0)
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if calculate_sum_pi_squared:
            sum_pi_squared = torch.concat(sum_pi_squared_lst, dim=0)

        # 动态 batch：恢复原始 batch 顺序
        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)
            if calculate_sum_pi_squared:
                sum_pi_squared = restore_dynamic_batch(sum_pi_squared, batch_idx_list)

        outputs = {"log_probs": log_probs}
        if calculate_entropy:
            outputs["entropys"] = entropys
        if calculate_sum_pi_squared:
            outputs["sum_pi_squared"] = sum_pi_squared
        return outputs

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        """执行 PPO 策略更新（训练模式）

        这是 PPO 训练的核心方法，实现策略梯度更新：
        1. 使用 PPO-Clip 目标函数：L = min(r(θ)A, clip(r(θ), 1-ε, 1+ε)A)
        2. 可选添加 KL 约束和熵奖励
        3. 支持多个 PPO epoch 和 mini-batch

        处理流程：
        1. 将数据切分为 mini-batch
        2. 对每个 epoch，遍历所有 mini-batch
        3. 对每个 mini-batch，进一步切分为 micro-batch 进行梯度累积
        4. 计算 policy loss, entropy loss, KL loss
        5. 反向传播，梯度累积后执行优化器步骤

        PPO 论文: https://arxiv.org/abs/1707.06347
        """
        # 确保在训练模式
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # 温度系数
        pad_token_id = data.meta_info.get("pad_token_id", 0)

        # 选择训练所需的键
        select_keys = [
            "responses",
            "response_mask",  # 用于区分 prompt 和 response
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",  # 旧策略的 log_prob（用于重要性采样）
            "advantages",  # 优势函数估计
        ]
        if self.use_prefix_grouper and "prompts" in data.batch.keys():
            select_keys.append("prompts")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")  # 参考策略的 log_prob（用于 KL 约束）
        # 如果存在预计算的 importance sampling 权重
        if "rollout_is_weights" in data.batch.keys():
            select_keys.append("rollout_is_weights")
        # 用于计算 rollout 相关指标
        if "rollout_log_probs" in data.batch.keys():
            select_keys.append("rollout_log_probs")

        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        non_tensor_select_keys = []
        if has_multi_modal_inputs:
            non_tensor_select_keys.append("multi_modal_inputs")
        if self.use_prefix_grouper and "uid" in data.non_tensor_batch.keys():
            non_tensor_select_keys.append("uid")

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        # 切分为 mini-batch，用于 PPO 更新
        # 详见 PPO 论文: https://arxiv.org/abs/1707.06347
        mini_batches = data.split(self.config.ppo_mini_batch_size)

        # 判断是否为纯 on-policy（单 mini-batch + 单 epoch）
        on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1

        metrics = {
            "actor/pg_loss": 0.0,
            "actor/kl_loss": 0.0,
        }

        # PPO 多 epoch 更新
        for _ in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(mini_batches):
                # 切分 micro-batch 用于梯度累积
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(
                        mini_batch, max_token_len=max_token_len, dp_group=torch.distributed.group.WORLD
                    )
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                # 每个 mini-batch 开始前清零梯度
                self.actor_optimizer.zero_grad()

                # 遍历 micro-batch 进行梯度累积
                for micro_batch in micro_batches:
                    micro_batch = micro_batch.to(get_device_id())
                    micro_batch_metrics = {}
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch, "pad_token_id": pad_token_id}
                    response_mask = model_inputs["response_mask"]
                    old_log_prob = model_inputs["old_log_probs"]
                    advantages = model_inputs["advantages"]

                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    # 只有需要计算熵奖励时才计算熵
                    calculate_entropy = self.config.calculate_entropy or (entropy_coeff != 0)

                    # 计算 loss 缩放因子（用于梯度累积）
                    if self.config.use_dynamic_bsz:
                        loss_scale_factor = response_mask.shape[0] / self.config.ppo_mini_batch_size
                    else:
                        loss_scale_factor = 1 / self.gradient_accumulation

                    # ====== 前向传播：计算当前策略的 log_prob ======
                    outputs = self._forward_micro_batch(
                        model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                    )
                    log_prob = outputs["log_probs"]
                    entropy = outputs["entropys"] if calculate_entropy else None

                    # 确定使用哪个 old_log_prob
                    # for fully_async_policy
                    if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                        old_log_prob = model_inputs["old_log_probs"]
                    else:
                        if on_policy:
                            # 纯 on-policy：使用当前 log_prob 的 detach 版本
                            old_log_prob = log_prob.detach()
                        else:
                            # off-policy：使用数据中存储的 old_log_probs
                            old_log_prob = model_inputs["old_log_probs"]

                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    # loss_mode 映射：
                    # vanilla -> verl.trainer.ppo.core_algos.compute_policy_loss_vanilla

                    # 获取预计算的 importance sampling 权重（如果有）
                    rollout_is_weights = model_inputs.get("rollout_is_weights", None)

                    # 获取策略损失计算函数
                    policy_loss_fn = get_policy_loss_fn(loss_mode)

                    # ====== 计算 PPO 策略损失 ======
                    pg_loss, pg_metrics = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        loss_agg_mode=loss_agg_mode,
                        config=self.config,
                        rollout_is_weights=rollout_is_weights,
                    )
                    micro_batch_metrics.update(pg_metrics)

                    # 计算 rollout 相关指标（用于 off-policy 设置下的监控）
                    rollout_log_prob = model_inputs.get("rollout_log_probs", None)
                    if loss_mode != "bypass_mode" and rollout_log_prob is not None:
                        from verl.trainer.ppo.rollout_corr_helper import compute_rollout_corr_metrics_from_logprobs

                        rollout_corr_metrics = compute_rollout_corr_metrics_from_logprobs(
                            log_prob=log_prob,
                            rollout_log_prob=rollout_log_prob,
                            response_mask=response_mask,
                        )
                        micro_batch_metrics.update(rollout_corr_metrics)

                    # 总损失 = 策略损失 - 熵奖励（熵越大越好，所以要减）
                    policy_loss = pg_loss
                    if calculate_entropy and entropy is not None:
                        entropy_agg = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        micro_batch_metrics["actor/entropy"] = entropy_agg.detach().item()
                        if entropy_coeff != 0:
                            policy_loss -= entropy_agg * entropy_coeff

                    # ====== 可选：添加 KL 约束损失 ======
                    if self.config.use_kl_loss:
                        ref_log_prob = model_inputs["ref_log_prob"]
                        kld = kl_penalty(
                            logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                        )
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        # KL loss 加权后加入总损失
                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] += kl_loss.detach().item() * loss_scale_factor
                        micro_batch_metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    # 缩放损失用于梯度累积
                    if self.config.use_dynamic_bsz:
                        loss = policy_loss * loss_scale_factor
                    else:
                        loss = policy_loss * loss_scale_factor

                    # ====== 反向传播 ======
                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    metrics["actor/pg_loss"] += pg_loss.detach().item() * loss_scale_factor
                    append_to_dict(metrics, micro_batch_metrics)

                # 所有 micro-batch 完成后执行优化器步骤
                grad_norm = self._optimizer_step()
                mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, mini_batch_metrics)

        # 清零梯度（安全措施）
        self.actor_optimizer.zero_grad()
        return metrics
