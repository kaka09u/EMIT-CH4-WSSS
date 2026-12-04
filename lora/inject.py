# # # lora/inject.py
# #
# # import torch.nn as nn
# #
# # from .layers import LoRALinear
# #
# #
# # def replace_linear_layer(
# #     module,
# #     child_name,
# #     r=8,
# #     lora_alpha=16,
# #     lora_dropout=0.1,
# # ):
# #     """
# #     将指定 Linear 层替换为 LoRALinear
# #     """
# #
# #     original_layer = getattr(module, child_name)
# #
# #     if not isinstance(original_layer, nn.Linear):
# #         return False
# #
# #     lora_layer = LoRALinear(
# #         original_linear=original_layer,
# #         r=r,
# #         lora_alpha=lora_alpha,
# #         lora_dropout=lora_dropout,
# #     )
# #
# #     setattr(module, child_name, lora_layer)
# #
# #     return True
# #
# #
# # def inject_lora_to_resblock(
# #     block,
# #     r=8,
# #     lora_alpha=16,
# #     lora_dropout=0.1,
# #     target_modules=None,
# # ):
# #     """
# #     向单个 ResidualAttentionBlock 注入 LoRA
# #
# #     OpenAI CLIP结构：
# #
# #     block
# #     ├── attn
# #     │   └── out_proj
# #     └── mlp
# #         ├── c_fc
# #         └── c_proj
# #     """
# #
# #     if target_modules is None:
# #         target_modules = [
# #             "attn.out_proj",
# #             # "mlp.c_fc",
# #             # "mlp.c_proj",
# #         ]
# #
# #     replaced_layers = []
# #
# #     for target in target_modules:
# #
# #         # attn.out_proj
# #         if "." in target:
# #
# #             parent_name, child_name = target.split(".")
# #
# #             if not hasattr(block, parent_name):
# #                 continue
# #
# #             parent_module = getattr(block, parent_name)
# #
# #             success = replace_linear_layer(
# #                 parent_module,
# #                 child_name,
# #                 r=r,
# #                 lora_alpha=lora_alpha,
# #                 lora_dropout=lora_dropout,
# #             )
# #
# #             if success:
# #                 replaced_layers.append(target)
# #
# #         # 直接子模块
# #         else:
# #
# #             success = replace_linear_layer(
# #                 block,
# #                 target,
# #                 r=r,
# #                 lora_alpha=lora_alpha,
# #                 lora_dropout=lora_dropout,
# #             )
# #
# #             if success:
# #                 replaced_layers.append(target)
# #
# #     return replaced_layers
# #
# #
# # def inject_lora(
# #     model,
# #     r=8,
# #     lora_alpha=16,
# #     lora_dropout=0.1,
# #     target_modules=None,
# #     target_layers=None,
# #     verbose=True,
# # ):
# #     """
# #     向CLIP Visual Transformer注入LoRA
# #
# #     Parameters
# #     ----------
# #     model:
# #         OpenAI CLIP model
# #
# #     r:
# #         LoRA rank
# #
# #     target_layers:
# #         指定注入哪些 transformer block
# #
# #         例如：
# #             [6,7,8,9,10,11]
# #
# #         如果为None：
# #             默认后6层
# #
# #     Returns
# #     -------
# #     model
# #     """
# #
# #     # 获取visual transformer blocks
# #     resblocks = model.visual.transformer.resblocks
# #
# #     total_layers = len(resblocks)
# #
# #     # 默认只注入后6层
# #     if target_layers is None:
# #
# #         target_layers = list(
# #             range(total_layers - 6, total_layers)
# #         )
# #
# #     if verbose:
# #         print("=" * 60)
# #         print("Inject LoRA into CLIP Visual Encoder")
# #         print(f"Total transformer layers: {total_layers}")
# #         print(f"Target layers: {target_layers}")
# #         print("=" * 60)
# #
# #     injected_info = {}
# #
# #     for layer_idx in target_layers:
# #
# #         if layer_idx < 0 or layer_idx >= total_layers:
# #             print(f"Skip invalid layer index: {layer_idx}")
# #             continue
# #
# #         block = resblocks[layer_idx]
# #
# #         replaced_layers = inject_lora_to_resblock(
# #             block,
# #             r=r,
# #             lora_alpha=lora_alpha,
# #             lora_dropout=lora_dropout,
# #             target_modules=target_modules,
# #         )
# #
# #         injected_info[layer_idx] = replaced_layers
# #
# #         if verbose:
# #
# #             print(f"[Layer {layer_idx}]")
# #
# #             for layer_name in replaced_layers:
# #                 print(f"  -> Injected: {layer_name}")
# #
# #     print("=" * 60)
# #     print("LoRA Injection Finished")
# #     print("=" * 60)
# #
# #     return model
# #
# #
# # def count_lora_parameters(model):
# #     """
# #     统计LoRA参数量
# #     """
# #
# #     total = 0
# #     trainable = 0
# #
# #     for name, param in model.named_parameters():
# #
# #         num_params = param.numel()
# #
# #         total += num_params
# #
# #         if param.requires_grad:
# #             trainable += num_params
# #
# #     print("=" * 60)
# #     print(f"Total Params:      {total:,}")
# #     print(f"Trainable Params:  {trainable:,}")
# #     print(
# #         f"Trainable Ratio:   "
# #         f"{100 * trainable / total:.4f}%"
# #     )
# #     print("=" * 60)
# #
# #
# # def print_lora_layers(model):
# #     """
# #     打印所有LoRA层
# #     """
# #
# #     print("=" * 60)
# #     print("LoRA Layers")
# #     print("=" * 60)
# #
# #     for name, module in model.named_modules():
# #
# #         if isinstance(module, LoRALinear):
# #
# #             print(name)
# #
# #     print("=" * 60)
#
# # lora/inject.py
#
# import torch.nn as nn
#
# from .layers import LoRALinear, LoRAMultiheadAttention
#
#
# def replace_linear_layer(
#     module,
#     child_name,
#     r=8,
#     lora_alpha=16,
#     lora_dropout=0.05,
# ):
#     """
#     将 module.child_name 对应的 nn.Linear 替换为 LoRALinear。
#     """
#
#     if not hasattr(module, child_name):
#         return False
#
#     original_layer = getattr(module, child_name)
#
#     if not isinstance(original_layer, nn.Linear):
#         return False
#
#     lora_layer = LoRALinear(
#         original_linear=original_layer,
#         r=r,
#         lora_alpha=lora_alpha,
#         lora_dropout=lora_dropout,
#     )
#
#     setattr(module, child_name, lora_layer)
#
#     return True
#
# # def replace_attention_layer(
# #     block,
# #     r=8,
# #     lora_alpha=16,
# #     lora_dropout=0.05,
# # ):
# #     """
# #     将 block.attn 从 nn.MultiheadAttention 替换为 LoRAMultiheadAttention。
# #
# #     这样 q/k/v/out 都会进入 LoRA 分支。
# #     """
# #
# #     if not hasattr(block, "attn"):
# #         return False
# #
# #     original_attn = block.attn
# #
# #     if not isinstance(original_attn, nn.MultiheadAttention):
# #         return False
# #
# #     lora_attn = LoRAMultiheadAttention(
# #         original_attn=original_attn,
# #         r=r,
# #         lora_alpha=lora_alpha,
# #         lora_dropout=lora_dropout,
# #     )
# #
# #     block.attn = lora_attn
# #
# #     return True
# def replace_attention_layer(
#     block,
#     r=8,
#     lora_alpha=16,
#     lora_dropout=0.05,
#     lora_targets=None,
# ):
#     if not hasattr(block, "attn"):
#         return False
#
#     original_attn = block.attn
#
#     if not isinstance(original_attn, nn.MultiheadAttention):
#         return False
#
#     lora_attn = LoRAMultiheadAttention(
#         original_attn=original_attn,
#         r=r,
#         lora_alpha=lora_alpha,
#         lora_dropout=lora_dropout,
#         lora_targets=lora_targets,
#     )
#
#     block.attn = lora_attn
#
#     return True
# lora/inject.py

import torch.nn as nn

from .layers import LoRALinear, LoRAMultiheadAttention


def replace_linear_layer(
    module,
    child_name,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
):
    """
    将 module.child_name 对应的 nn.Linear 替换为 LoRALinear。
    """

    if not hasattr(module, child_name):
        return False

    original_layer = getattr(module, child_name)

    if not isinstance(original_layer, nn.Linear):
        return False

    lora_layer = LoRALinear(
        original_linear=original_layer,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )

    lora_layer = lora_layer.to(
        device=original_layer.weight.device,
        dtype=original_layer.weight.dtype,
    )

    setattr(module, child_name, lora_layer)

    return True


def replace_attention_layer(
    block,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    lora_targets=None,
):
    """
    将 block.attn 从 nn.MultiheadAttention 替换为 LoRAMultiheadAttention。
    """

    if not hasattr(block, "attn"):
        return False

    original_attn = block.attn

    if not isinstance(original_attn, nn.MultiheadAttention):
        return False

    lora_attn = LoRAMultiheadAttention(
        original_attn=original_attn,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_targets=lora_targets,
    )

    lora_attn = lora_attn.to(
        device=original_attn.in_proj_weight.device,
        dtype=original_attn.in_proj_weight.dtype,
    )

    block.attn = lora_attn

    return True


def inject_lora_to_resblock(
    block,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=None,
):
    """
    向单个 CLIP ResidualAttentionBlock 注入 LoRA。

    支持：
        attn.q
        attn.k
        attn.v
        attn.out
        attn.qk
        attn.qv
        attn.kv
        attn.qkv
        attn.qkv_out
        mlp.c_fc
        mlp.c_proj
    """

    if target_modules is None:
        target_modules = [
            "attn.qkv_out",
        ]

    replaced_layers = []

    attn_targets = set()

    for target in target_modules:

        if target == "attn.q":
            attn_targets.add("q")
            continue

        if target == "attn.k":
            attn_targets.add("k")
            continue

        if target == "attn.v":
            attn_targets.add("v")
            continue

        if target == "attn.out":
            attn_targets.add("out")
            continue

        if target == "attn.qk":
            attn_targets.update(["q", "k"])
            continue

        if target == "attn.qv":
            attn_targets.update(["q", "v"])
            continue

        if target == "attn.kv":
            attn_targets.update(["k", "v"])
            continue

        if target == "attn.qkv":
            attn_targets.update(["q", "k", "v"])
            continue

        if target == "attn.qkv_out":
            attn_targets.update(["q", "k", "v", "out"])
            continue

        if target == "mlp.c_fc":
            success = replace_linear_layer(
                block.mlp,
                "c_fc",
                r=r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )

            if success:
                replaced_layers.append(target)

            continue

        if target == "mlp.c_proj":
            success = replace_linear_layer(
                block.mlp,
                "c_proj",
                r=r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )

            if success:
                replaced_layers.append(target)

            continue

        print(f"Skip unsupported target module: {target}")

    if len(attn_targets) > 0:
        success = replace_attention_layer(
            block=block,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_targets=sorted(list(attn_targets)),
        )

        if success:
            for name in sorted(list(attn_targets)):
                replaced_layers.append(f"attn.{name}")

    return replaced_layers


def inject_lora(
    model,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=None,
    target_layers=None,
    verbose=True,
):
    """
    向 CLIP Visual Transformer 注入 LoRA。
    """

    if not hasattr(model, "visual"):
        raise AttributeError("model has no attribute 'visual'.")

    if not hasattr(model.visual, "transformer"):
        raise AttributeError("model.visual has no attribute 'transformer'.")

    if not hasattr(model.visual.transformer, "resblocks"):
        raise AttributeError(
            "model.visual.transformer has no attribute 'resblocks'."
        )

    resblocks = model.visual.transformer.resblocks

    total_layers = len(resblocks)

    if target_layers is None:
        target_layers = list(
            range(
                max(0, total_layers - 6),
                total_layers,
            )
        )

    if target_modules is None:
        target_modules = [
            "attn.qkv_out",
        ]

    if verbose:
        print("=" * 60)
        print("Inject LoRA into CLIP Visual Encoder")
        print(f"Total transformer layers: {total_layers}")
        print(f"Target layers: {target_layers}")
        print(f"Target modules: {target_modules}")
        print(f"LoRA r: {r}")
        print(f"LoRA alpha: {lora_alpha}")
        print(f"LoRA dropout: {lora_dropout}")
        print("=" * 60)

    injected_info = {}

    for layer_idx in target_layers:

        if layer_idx < 0 or layer_idx >= total_layers:
            print(f"Skip invalid layer index: {layer_idx}")
            continue

        block = resblocks[layer_idx]

        replaced_layers = inject_lora_to_resblock(
            block=block,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
        )

        injected_info[layer_idx] = replaced_layers

        if verbose:
            print(f"[Layer {layer_idx}]")

            if len(replaced_layers) == 0:
                print("  -> No layer injected")

            for layer_name in replaced_layers:
                print(f"  -> Injected: {layer_name}")

    if verbose:
        print("=" * 60)
        print("LoRA Injection Finished")
        print("=" * 60)

    return model


def count_lora_parameters(model):
    """
    统计模型总参数量和可训练参数量。
    """

    total = 0
    trainable = 0

    for _, param in model.named_parameters():

        num_params = param.numel()

        total += num_params

        if param.requires_grad:
            trainable += num_params

    print("=" * 60)
    print(f"Total Params:      {total:,}")
    print(f"Trainable Params:  {trainable:,}")

    if total > 0:
        print(f"Trainable Ratio:   {100 * trainable / total:.4f}%")

    print("=" * 60)


def print_lora_layers(model):
    """
    打印所有 LoRA 层名称。
    """

    print("=" * 60)
    print("LoRA Layers")
    print("=" * 60)

    found = False

    for name, module in model.named_modules():

        if isinstance(module, LoRALinear):
            print(name)
            found = True

        if isinstance(module, LoRAMultiheadAttention):
            print(name)
            found = True

    if not found:
        print("No LoRA layer found.")

    print("=" * 60)
#
# # def inject_lora_to_resblock(
# #     block,
# #     r=8,
# #     lora_alpha=16,
# #     lora_dropout=0.05,
# #     target_modules=None,
# # ):
# #     """
# #     向单个 CLIP ResidualAttentionBlock 注入 LoRA。
# #
# #     推荐第一版只注入：
# #         attn.out_proj
# #
# #     不建议第一版默认注入 mlp.c_fc / mlp.c_proj，
# #     否则可训练参数变多，CAM 可能更分散。
# #     """
# #
# #     if target_modules is None:
# #         target_modules = [
# #             "attn.out_proj",
# #         ]
# #
# #     replaced_layers = []
# #
# #     for target in target_modules:
# #
# #         # 例如 attn.out_proj / mlp.c_fc / mlp.c_proj
# #         if "." in target:
# #
# #             parts = target.split(".")
# #
# #             if len(parts) != 2:
# #                 print(f"Skip unsupported target format: {target}")
# #                 continue
# #
# #             parent_name, child_name = parts
# #
# #             if not hasattr(block, parent_name):
# #                 print(f"Skip missing parent module: {parent_name}")
# #                 continue
# #
# #             parent_module = getattr(block, parent_name)
# #
# #             success = replace_linear_layer(
# #                 parent_module,
# #                 child_name,
# #                 r=r,
# #                 lora_alpha=lora_alpha,
# #                 lora_dropout=lora_dropout,
# #             )
# #
# #             if success:
# #                 replaced_layers.append(target)
# #
# #         # 直接替换 block 下的 Linear
# #         else:
# #
# #             success = replace_linear_layer(
# #                 block,
# #                 target,
# #                 r=r,
# #                 lora_alpha=lora_alpha,
# #                 lora_dropout=lora_dropout,
# #             )
# #
# #             if success:
# #                 replaced_layers.append(target)
# #
# #     return replaced_layers
# #
# # 替换
# # def inject_lora_to_resblock(
# #     block,
# #     r=8,
# #     lora_alpha=16,
# #     lora_dropout=0.05,
# #     target_modules=None,
# # ):
# #     """
# #     向单个 CLIP ResidualAttentionBlock 注入 LoRA。
# #
# #     支持：
# #         attn.qkv_out : q/k/v/out
# #         mlp.c_fc
# #         mlp.c_proj
# #     """
# #
# #     if target_modules is None:
# #         target_modules = [
# #             "attn.qkv_out",
# #         ]
# #
# #     replaced_layers = []
# #
# #     for target in target_modules:
# #
# #         # =====================================================
# #         # 整体替换 attention
# #         # =====================================================
# #         if target == "attn.qkv_out":
# #
# #             success = replace_attention_layer(
# #                 block=block,
# #                 r=r,
# #                 lora_alpha=lora_alpha,
# #                 lora_dropout=lora_dropout,
# #             )
# #
# #             if success:
# #                 replaced_layers.append(target)
# #
# #             continue
# #
# #         # =====================================================
# #         # 替换 MLP Linear
# #         # =====================================================
# #         if target == "mlp.c_fc":
# #
# #             success = replace_linear_layer(
# #                 block.mlp,
# #                 "c_fc",
# #                 r=r,
# #                 lora_alpha=lora_alpha,
# #                 lora_dropout=lora_dropout,
# #             )
# #
# #             if success:
# #                 replaced_layers.append(target)
# #
# #             continue
# #
# #         if target == "mlp.c_proj":
# #
# #             success = replace_linear_layer(
# #                 block.mlp,
# #                 "c_proj",
# #                 r=r,
# #                 lora_alpha=lora_alpha,
# #                 lora_dropout=lora_dropout,
# #             )
# #
# #             if success:
# #                 replaced_layers.append(target)
# #
# #             continue
# #
# #         print(f"Skip unsupported target module: {target}")
# #
# #     return replaced_layers
#
# def inject_lora_to_resblock(
#     block,
#     r=8,
#     lora_alpha=16,
#     lora_dropout=0.05,
#     target_modules=None,
# ):
#     """
#     支持：
#         attn.q
#         attn.k
#         attn.v
#         attn.out
#         attn.qk
#         attn.qv
#         attn.kv
#         attn.qkv
#         attn.qkv_out
#         mlp.c_fc
#         mlp.c_proj
#     """
#
#     if target_modules is None:
#         target_modules = ["attn.qkv_out"]
#
#     replaced_layers = []
#
#     attn_targets = set()
#
#     for target in target_modules:
#
#         if target == "attn.q":
#             attn_targets.add("q")
#             continue
#
#         if target == "attn.k":
#             attn_targets.add("k")
#             continue
#
#         if target == "attn.v":
#             attn_targets.add("v")
#             continue
#
#         if target == "attn.out":
#             attn_targets.add("out")
#             continue
#
#         if target == "attn.qk":
#             attn_targets.update(["q", "k"])
#             continue
#
#         if target == "attn.qv":
#             attn_targets.update(["q", "v"])
#             continue
#
#         if target == "attn.kv":
#             attn_targets.update(["k", "v"])
#             continue
#
#         if target == "attn.qkv":
#             attn_targets.update(["q", "k", "v"])
#             continue
#
#         if target == "attn.qkv_out":
#             attn_targets.update(["q", "k", "v", "out"])
#             continue
#
#         if target == "mlp.c_fc":
#             success = replace_linear_layer(
#                 block.mlp,
#                 "c_fc",
#                 r=r,
#                 lora_alpha=lora_alpha,
#                 lora_dropout=lora_dropout,
#             )
#
#             if success:
#                 replaced_layers.append(target)
#
#             continue
#
#         if target == "mlp.c_proj":
#             success = replace_linear_layer(
#                 block.mlp,
#                 "c_proj",
#                 r=r,
#                 lora_alpha=lora_alpha,
#                 lora_dropout=lora_dropout,
#             )
#
#             if success:
#                 replaced_layers.append(target)
#
#             continue
#
#         print(f"Skip unsupported target module: {target}")
#
#     if len(attn_targets) > 0:
#         success = replace_attention_layer(
#             block=block,
#             r=r,
#             lora_alpha=lora_alpha,
#             lora_dropout=lora_dropout,
#             lora_targets=sorted(list(attn_targets)),
#         )
#
#         if success:
#             for name in sorted(list(attn_targets)):
#                 replaced_layers.append(f"attn.{name}")
#
#     return replaced_layers
#
# def inject_lora(
#     model,
#     r=8,
#     lora_alpha=16,
#     lora_dropout=0.05,
#     target_modules=None,
#     target_layers=None,
#     verbose=True,
# ):
#     """
#     向 CLIP Visual Transformer 注入 LoRA。
#
#     Parameters
#     ----------
#     model:
#         CLIP 模型。
#
#     r:
#         LoRA rank。
#
#     lora_alpha:
#         LoRA scaling 参数。
#
#     lora_dropout:
#         LoRA dropout。
#
#     target_modules:
#         需要替换的模块名。
#         推荐第一版：
#             ["attn.out_proj"]
#
#     target_layers:
#         注入哪些 transformer block。
#         例如：
#             [6, 7, 8, 9, 10, 11]
#
#         如果为 None：
#             默认后 6 层。
#
#     Returns
#     -------
#     model:
#         已注入 LoRA 的模型。
#     """
#
#     if not hasattr(model, "visual"):
#         raise AttributeError("model has no attribute 'visual'.")
#
#     if not hasattr(model.visual, "transformer"):
#         raise AttributeError("model.visual has no attribute 'transformer'.")
#
#     if not hasattr(model.visual.transformer, "resblocks"):
#         raise AttributeError(
#             "model.visual.transformer has no attribute 'resblocks'."
#         )
#
#     resblocks = model.visual.transformer.resblocks
#
#     total_layers = len(resblocks)
#
#     if target_layers is None:
#         target_layers = list(range(max(0, total_layers - 6), total_layers))
#
#     if target_modules is None:
#         target_modules = [
#             "attn.out_proj",
#         ]
#
#     if verbose:
#         print("=" * 60)
#         print("Inject LoRA into CLIP Visual Encoder")
#         print(f"Total transformer layers: {total_layers}")
#         print(f"Target layers: {target_layers}")
#         print(f"Target modules: {target_modules}")
#         print(f"LoRA r: {r}")
#         print(f"LoRA alpha: {lora_alpha}")
#         print(f"LoRA dropout: {lora_dropout}")
#         print("=" * 60)
#
#     injected_info = {}
#
#     for layer_idx in target_layers:
#
#         if layer_idx < 0 or layer_idx >= total_layers:
#             print(f"Skip invalid layer index: {layer_idx}")
#             continue
#
#         block = resblocks[layer_idx]
#
#         replaced_layers = inject_lora_to_resblock(
#             block,
#             r=r,
#             lora_alpha=lora_alpha,
#             lora_dropout=lora_dropout,
#             target_modules=target_modules,
#         )
#
#         injected_info[layer_idx] = replaced_layers
#
#         if verbose:
#             print(f"[Layer {layer_idx}]")
#
#             if len(replaced_layers) == 0:
#                 print("  -> No layer injected")
#
#             for layer_name in replaced_layers:
#                 print(f"  -> Injected: {layer_name}")
#
#     if verbose:
#         print("=" * 60)
#         print("LoRA Injection Finished")
#         print("=" * 60)
#
#     return model
#
#
# def count_lora_parameters(model):
#     """
#     统计模型总参数量和可训练参数量。
#     """
#
#     total = 0
#     trainable = 0
#
#     for _, param in model.named_parameters():
#
#         num_params = param.numel()
#
#         total += num_params
#
#         if param.requires_grad:
#             trainable += num_params
#
#     print("=" * 60)
#     print(f"Total Params:      {total:,}")
#     print(f"Trainable Params:  {trainable:,}")
#
#     if total > 0:
#         print(f"Trainable Ratio:   {100 * trainable / total:.4f}%")
#
#     print("=" * 60)
#
#
# def print_lora_layers(model):
#     """
#     打印所有 LoRA 层名称。
#     """
#
#     print("=" * 60)
#     print("LoRA Layers")
#     print("=" * 60)
#
#     found = False
#
#     for name, module in model.named_modules():
#
#         if isinstance(module, LoRALinear):
#             print(name)
#             found = True
#
#     if not found:
#         print("No LoRA layer found.")
#
#     print("=" * 60)