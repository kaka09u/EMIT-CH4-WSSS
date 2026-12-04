# lora/layers.py

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    LoRA Linear Layer

    用于替换 nn.Linear

    原始权重冻结：
        y = Wx

    LoRA新增：
        y = Wx + BAx

    其中：
        A: [r, in_features]
        B: [out_features, r]

    rank r 一般远小于原始维度
    """

    def __init__(
        self,
        original_linear: nn.Linear,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
    ):
        super().__init__()

        # 保存原始 linear
        self.original_linear = original_linear

        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features

        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")

        # rank
        self.r = r

        # scaling
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r

        # dropout
        self.lora_dropout = nn.Dropout(lora_dropout)

        # 冻结原始权重
        self.original_linear.weight.requires_grad = False

        if self.original_linear.bias is not None:
            self.original_linear.bias.requires_grad = False

        # # LoRA A
        # self.lora_A = nn.Parameter(
        #     torch.zeros(r, self.in_features)
        # )
        #
        # # LoRA B
        # self.lora_B = nn.Parameter(
        #     torch.zeros(self.out_features, r)
        # )
        dtype = original_linear.weight.dtype
        device = original_linear.weight.device

        self.lora_A = nn.Parameter(
            torch.zeros(
                r,
                self.in_features,
                dtype=dtype,
                device=device,
            )
        )

        self.lora_B = nn.Parameter(
            torch.zeros(
                self.out_features,
                r,
                dtype=dtype,
                device=device,
            )
        )

        # 初始化
        self.reset_parameters()

    def reset_parameters(self):
        """
        LoRA初始化

        A:
            kaiming

        B:
            zero

        这样初始时：
            BA ≈ 0

        不会破坏原始模型
        """

        nn.init.kaiming_uniform_(
            self.lora_A,
            a=math.sqrt(5)
        )

        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        """
        forward

        原始输出：
            Wx

        LoRA输出：
            BAx
        """

        # 原始 linear 输出
        original_output = self.original_linear(x)

        # LoRA分支
        lora_output = self.lora_dropout(x)

        # x @ A^T
        lora_output = F.linear(
            lora_output,
            self.lora_A
        )

        # (xA) @ B^T
        lora_output = F.linear(
            lora_output,
            self.lora_B
        )

        # scaling
        lora_output = lora_output * self.scaling

        # 最终输出
        return original_output + lora_output

    @property
    def weight(self):
        """
        兼容部分CLIP代码
        """
        return self.original_linear.weight

    @property
    def bias(self):
        return self.original_linear.bias


# class LoRAMultiheadAttention(nn.Module):
#     """
#     用于替换 nn.MultiheadAttention。
#
#     作用：
#         1. 对 q/k/v 的 in_proj_weight 增加 LoRA
#         2. 对 out_proj 增加 LoRA
#         3. 保留原始 attention 权重不变
#     """
#
#     def __init__(
#         self,
#         original_attn: nn.MultiheadAttention,
#         r: int = 4,
#         lora_alpha: int = 8,
#         lora_dropout: float = 0.1,
#     ):
#         super().__init__()
#
#         self.original_attn = original_attn
#
#         self.embed_dim = original_attn.embed_dim
#         self.num_heads = original_attn.num_heads
#         self.dropout = original_attn.dropout
#         self.batch_first = original_attn.batch_first
#
#         self.r = r
#         self.lora_alpha = lora_alpha
#         self.scaling = lora_alpha / r
#
#         self.lora_dropout = nn.Dropout(lora_dropout)
#
#         # 冻结原始 attention 参数
#         for p in self.original_attn.parameters():
#             p.requires_grad = False
#
#         dtype = original_attn.in_proj_weight.dtype
#         device = original_attn.in_proj_weight.device
#
#         # q/k/v 共用 in_proj_weight，shape = [3*embed_dim, embed_dim]
#         self.in_proj_lora_A = nn.Parameter(
#             torch.zeros(
#                 r,
#                 self.embed_dim,
#                 dtype=dtype,
#                 device=device,
#             )
#         )
#
#         self.in_proj_lora_B = nn.Parameter(
#             torch.zeros(
#                 3 * self.embed_dim,
#                 r,
#                 dtype=dtype,
#                 device=device,
#             )
#         )
#
#         # out_proj 使用现有 LoRALinear 包装
#         self.out_proj = LoRALinear(
#             original_linear=original_attn.out_proj,
#             r=r,
#             lora_alpha=lora_alpha,
#             lora_dropout=lora_dropout,
#         )
#
#         self.reset_parameters()
#
#     def reset_parameters(self):
#         nn.init.kaiming_uniform_(
#             self.in_proj_lora_A,
#             a=math.sqrt(5)
#         )
#
#         nn.init.zeros_(
#             self.in_proj_lora_B
#         )
#
#     def forward(
#         self,
#         query,
#         key,
#         value,
#         key_padding_mask=None,
#         need_weights=True,
#         attn_mask=None,
#     ):
#         """
#         输入一般为：
#             query/key/value: [L, B, C]
#
#         CLIP 中 batch_first=False。
#         """
#
#         # 原始 qkv 权重
#         base_in_proj_weight = self.original_attn.in_proj_weight
#
#         # LoRA qkv 权重增量
#         delta_in_proj_weight = (
#             self.in_proj_lora_B @ self.in_proj_lora_A
#         ) * self.scaling
#
#         # 合成后的 qkv 权重
#         in_proj_weight = base_in_proj_weight + delta_in_proj_weight
#
#         # out_proj 权重也需要带 LoRA
#         out_proj_weight = (
#             self.out_proj.original_linear.weight
#             + (self.out_proj.lora_B @ self.out_proj.lora_A)
#             * self.out_proj.scaling
#         )
#
#         out_proj_bias = self.out_proj.original_linear.bias
#
#         attn_output, attn_weights = F.multi_head_attention_forward(
#             query=query,
#             key=key,
#             value=value,
#             embed_dim_to_check=self.embed_dim,
#             num_heads=self.num_heads,
#             in_proj_weight=in_proj_weight,
#             in_proj_bias=self.original_attn.in_proj_bias,
#             bias_k=self.original_attn.bias_k,
#             bias_v=self.original_attn.bias_v,
#             add_zero_attn=self.original_attn.add_zero_attn,
#             dropout_p=self.dropout,
#             out_proj_weight=out_proj_weight,
#             out_proj_bias=out_proj_bias,
#             training=self.training,
#             key_padding_mask=key_padding_mask,
#             need_weights=need_weights,
#             attn_mask=attn_mask,
#         )
#
#         return attn_output, attn_weights
#
#     @property
#     def in_proj_weight(self):
#         return self.original_attn.in_proj_weight
#
#     @property
#     def in_proj_bias(self):
#         return self.original_attn.in_proj_bias
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRAMultiheadAttention(nn.Module):
    """
    用于替换 nn.MultiheadAttention。

    支持单独控制：
        attn.q
        attn.k
        attn.v
        attn.out

    也支持组合：
        attn.qk
        attn.qkv
        attn.qkv_out
    """

    def __init__(
        self,
        original_attn,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        lora_targets=None,
    ):
        super().__init__()

        self.original_attn = original_attn

        self.embed_dim = original_attn.embed_dim
        self.num_heads = original_attn.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.dropout = original_attn.dropout
        self.batch_first = original_attn.batch_first

        assert self.head_dim * self.num_heads == self.embed_dim

        if lora_targets is None:
            lora_targets = ["q", "k", "v", "out"]

        self.lora_targets = set(lora_targets)

        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r
        self.lora_dropout = nn.Dropout(lora_dropout)

        self.device = original_attn.in_proj_weight.device
        self.dtype = original_attn.in_proj_weight.dtype

        self._init_lora("q")
        self._init_lora("k")
        self._init_lora("v")
        self._init_lora("out")

        self.to(
            device=self.device,
            dtype=self.dtype,
        )

    def _init_lora(self, name):
        if name not in self.lora_targets:
            return

        A = nn.Parameter(
            torch.zeros(
                self.r,
                self.embed_dim,
                device=self.device,
                dtype=self.dtype,
            )
        )

        B = nn.Parameter(
            torch.zeros(
                self.embed_dim,
                self.r,
                device=self.device,
                dtype=self.dtype,
            )
        )

        nn.init.kaiming_uniform_(A, a=math.sqrt(5))
        nn.init.zeros_(B)

        setattr(self, f"{name}_lora_A", A)
        setattr(self, f"{name}_lora_B", B)

    def _apply_lora(self, x, name):
        if name not in self.lora_targets:
            return torch.zeros_like(x)

        A = getattr(self, f"{name}_lora_A")
        B = getattr(self, f"{name}_lora_B")

        return F.linear(
            F.linear(
                self.lora_dropout(x),
                A,
            ),
            B,
        ) * self.scaling

    def forward(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None,
        average_attn_weights=True,
        is_causal=False,
    ):
        if self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        L, N, C = query.shape
        S = key.shape[0]

        in_proj_weight = self.original_attn.in_proj_weight
        in_proj_bias = self.original_attn.in_proj_bias

        W_q, W_k, W_v = in_proj_weight.chunk(3, dim=0)

        if in_proj_bias is not None:
            b_q, b_k, b_v = in_proj_bias.chunk(3, dim=0)
        else:
            b_q = b_k = b_v = None

        q = F.linear(query, W_q, b_q)
        k = F.linear(key, W_k, b_k)
        v = F.linear(value, W_v, b_v)

        q = q + self._apply_lora(query, "q")
        k = k + self._apply_lora(key, "k")
        v = v + self._apply_lora(value, "v")

        q = q.contiguous().view(
            L,
            N * self.num_heads,
            self.head_dim,
        ).transpose(0, 1)

        k = k.contiguous().view(
            S,
            N * self.num_heads,
            self.head_dim,
        ).transpose(0, 1)

        v = v.contiguous().view(
            S,
            N * self.num_heads,
            self.head_dim,
        ).transpose(0, 1)

        q = q * (self.head_dim ** -0.5)

        attn_weights = torch.bmm(
            q,
            k.transpose(1, 2),
        )

        if attn_mask is not None:
            if attn_mask.dim() == 2:
                attn_weights = attn_weights + attn_mask.unsqueeze(0)
            elif attn_mask.dim() == 3:
                attn_weights = attn_weights + attn_mask

        attn_weights = F.softmax(
            attn_weights,
            dim=-1,
        )

        if self.training and self.dropout > 0:
            attn_weights = F.dropout(
                attn_weights,
                p=self.dropout,
            )

        attn_output = torch.bmm(
            attn_weights,
            v,
        )

        attn_output = attn_output.transpose(0, 1).contiguous().view(
            L,
            N,
            self.embed_dim,
        )

        out = self.original_attn.out_proj(attn_output)

        out = out + self._apply_lora(
            attn_output,
            "out",
        )

        attn_weights = attn_weights.view(
            N,
            self.num_heads,
            L,
            S,
        )

        if average_attn_weights:
            attn_weights = attn_weights.mean(dim=1)

        if self.batch_first:
            out = out.transpose(0, 1)

        return out, attn_weights

