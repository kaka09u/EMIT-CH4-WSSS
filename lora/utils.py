# # lora/utils.py
#
# import os
# import torch
#
# from .layers import LoRALinear
#
#
# def mark_only_lora_as_trainable(model):
#     """
#     冻结原始CLIP参数
#     仅训练LoRA参数
#     """
#
#     # 先冻结所有参数
#     for param in model.parameters():
#         param.requires_grad = False
#
#     # 只开启LoRA参数
#     for module in model.modules():
#
#         if isinstance(module, LoRALinear):
#
#             module.lora_A.requires_grad = True
#             module.lora_B.requires_grad = True
#
#     print("=" * 60)
#     print("Trainable Parameters")
#     print("=" * 60)
#
#     for name, param in model.named_parameters():
#
#         if param.requires_grad:
#             print(name)
#
#     print("=" * 60)
#
#
# def get_lora_state_dict(model):
#     """
#     仅提取LoRA参数
#     """
#
#     lora_state_dict = {}
#
#     for name, module in model.named_modules():
#
#         if isinstance(module, LoRALinear):
#
#             lora_state_dict[f"{name}.lora_A"] = (
#                 module.lora_A.detach().cpu()
#             )
#
#             lora_state_dict[f"{name}.lora_B"] = (
#                 module.lora_B.detach().cpu()
#             )
#
#     return lora_state_dict
#
#
# def save_lora_weights(
#     model,
#     save_path,
# ):
#     """
#     保存LoRA权重
#     """
#
#     os.makedirs(
#         os.path.dirname(save_path),
#         exist_ok=True
#     )
#
#     lora_state_dict = get_lora_state_dict(model)
#
#     torch.save(
#         lora_state_dict,
#         save_path
#     )
#
#     print("=" * 60)
#     print(f"LoRA weights saved:")
#     print(save_path)
#     print("=" * 60)
#
#
# def load_lora_weights(
#     model,
#     load_path,
#     strict=True,
# ):
#     """
#     加载LoRA权重
#     """
#
#     state_dict = torch.load(
#         load_path,
#         map_location="cpu"
#     )
#
#     loaded_keys = []
#
#     for name, module in model.named_modules():
#
#         if isinstance(module, LoRALinear):
#
#             key_A = f"{name}.lora_A"
#             key_B = f"{name}.lora_B"
#
#             if key_A in state_dict:
#                 # module.lora_A.data.copy_(
#                 #     state_dict[key_A]
#                 # )
#                 module.lora_A.data.copy_(
#                     state_dict[key_A].to(
#                         device=module.lora_A.device,
#                         dtype=module.lora_A.dtype,
#                     )
#                 )
#                 loaded_keys.append(key_A)
#
#             elif strict:
#                 raise KeyError(f"Missing key: {key_A}")
#
#             if key_B in state_dict:
#                 # module.lora_B.data.copy_(
#                 #     state_dict[key_B]
#                 # )
#                 module.lora_B.data.copy_(
#                     state_dict[key_B].to(
#                         device=module.lora_B.device,
#                         dtype=module.lora_B.dtype,
#                     )
#                 )
#                 loaded_keys.append(key_B)
#
#             elif strict:
#                 raise KeyError(f"Missing key: {key_B}")
#
#     print("=" * 60)
#     print("Loaded LoRA Weights")
#     print("=" * 60)
#
#     for key in loaded_keys:
#         print(key)
#
#     print("=" * 60)
#
#     return model
#
#
# def print_trainable_parameters(model):
#     """
#     打印可训练参数统计
#     """
#
#     total_params = 0
#     trainable_params = 0
#
#     for param in model.parameters():
#
#         num_params = param.numel()
#
#         total_params += num_params
#
#         if param.requires_grad:
#             trainable_params += num_params
#
#     print("=" * 60)
#     print(f"Total Params:      {total_params:,}")
#     print(f"Trainable Params:  {trainable_params:,}")
#
#     ratio = 100 * trainable_params / total_params
#
#     print(f"Trainable Ratio:   {ratio:.4f}%")
#     print("=" * 60)
# lora/utils.py

import os
import torch

from .layers import LoRALinear


# def mark_only_lora_as_trainable(
#     model,
#     train_logit_scale=False,
# ):
#     """
#     冻结原始 CLIP 参数，仅训练 LoRA 参数。
#
#     train_logit_scale:
#         是否额外训练 CLIP 的 logit_scale。
#         第一版可以设为 False。
#     """
#
#     for param in model.parameters():
#         param.requires_grad = False
#
#     for module in model.modules():
#
#         if isinstance(module, LoRALinear):
#             module.lora_A.requires_grad = True
#             module.lora_B.requires_grad = True
#
#     if train_logit_scale and hasattr(model, "logit_scale"):
#         model.logit_scale.requires_grad = True
#
#     print("=" * 60)
#     print("Trainable Parameters")
#     print("=" * 60)
#
#     found = False
#
#     for name, param in model.named_parameters():
#
#         if param.requires_grad:
#             print(name)
#             found = True
#
#     if not found:
#         print("No trainable parameter found.")
#
#     print("=" * 60)
# 替换
def mark_only_lora_as_trainable(
    model,
    train_logit_scale=False,
):
    """
    冻结原始 CLIP 参数，仅训练所有名字中包含 lora 的参数。
    """

    for name, param in model.named_parameters():

        if "lora" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    if train_logit_scale and hasattr(model, "logit_scale"):
        model.logit_scale.requires_grad = True

    print("=" * 60)
    print("Trainable Parameters")
    print("=" * 60)

    found = False

    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name)
            found = True

    if not found:
        print("No trainable parameter found.")

    print("=" * 60)

# def get_lora_state_dict(model):
#     """
#     仅提取 LoRA 参数。
#     """
#
#     lora_state_dict = {}
#
#     for name, module in model.named_modules():
#
#         if isinstance(module, LoRALinear):
#
#             lora_state_dict[f"{name}.lora_A"] = (
#                 module.lora_A.detach().cpu()
#             )
#
#             lora_state_dict[f"{name}.lora_B"] = (
#                 module.lora_B.detach().cpu()
#             )
#
#     return lora_state_dict
# 替换
def get_lora_state_dict(model):
    """
    保存所有名字中包含 lora 的参数。
    """

    lora_state_dict = {}

    for name, param in model.named_parameters():

        if "lora" in name:
            lora_state_dict[name] = param.detach().cpu()

    return lora_state_dict

def save_lora_weights(
    model,
    save_path,
):
    """
    保存 LoRA 权重。
    """

    save_dir = os.path.dirname(save_path)

    if save_dir != "":
        os.makedirs(save_dir, exist_ok=True)

    lora_state_dict = get_lora_state_dict(model)

    if len(lora_state_dict) == 0:
        raise RuntimeError("No LoRA parameters found. Did you inject LoRA?")

    torch.save(
        lora_state_dict,
        save_path,
    )

    print("=" * 60)
    print("LoRA weights saved:")
    print(save_path)
    print("=" * 60)


# def load_lora_weights(
#     model,
#     load_path,
#     strict=True,
# ):
#     """
#     加载 LoRA 权重。
#
#     会自动把 checkpoint 中的权重转换到当前模型 LoRA 参数的 device 和 dtype。
#     """
#
#     if not os.path.exists(load_path):
#         raise FileNotFoundError(f"LoRA weight not found: {load_path}")
#
#     state_dict = torch.load(
#         load_path,
#         map_location="cpu",
#     )
#
#     loaded_keys = []
#
#     for name, module in model.named_modules():
#
#         if not isinstance(module, LoRALinear):
#             continue
#
#         key_A = f"{name}.lora_A"
#         key_B = f"{name}.lora_B"
#
#         if key_A in state_dict:
#
#             module.lora_A.data.copy_(
#                 state_dict[key_A].to(
#                     device=module.lora_A.device,
#                     dtype=module.lora_A.dtype,
#                 )
#             )
#
#             loaded_keys.append(key_A)
#
#         elif strict:
#             raise KeyError(f"Missing key: {key_A}")
#
#         if key_B in state_dict:
#
#             module.lora_B.data.copy_(
#                 state_dict[key_B].to(
#                     device=module.lora_B.device,
#                     dtype=module.lora_B.dtype,
#                 )
#             )
#
#             loaded_keys.append(key_B)
#
#         elif strict:
#             raise KeyError(f"Missing key: {key_B}")
#
#     if strict and len(loaded_keys) == 0:
#         raise RuntimeError(
#             "No LoRA weights loaded. "
#             "Please check whether LoRA was injected before loading."
#         )
#
#     print("=" * 60)
#     print("Loaded LoRA Weights")
#     print("=" * 60)
#
#     for key in loaded_keys:
#         print(key)
#
#     print("=" * 60)
#
#     return model
def load_lora_weights(
    model,
    load_path,
    strict=True,
):
    """
    加载所有名字中包含 lora 的参数。
    """

    if not os.path.exists(load_path):
        raise FileNotFoundError(f"LoRA weight not found: {load_path}")

    state_dict = torch.load(
        load_path,
        map_location="cpu",
    )

    model_state = dict(model.named_parameters())

    loaded_keys = []

    for key, value in state_dict.items():

        if key not in model_state:

            if strict:
                raise KeyError(f"Unexpected LoRA key: {key}")
            else:
                continue

        model_state[key].data.copy_(
            value.to(
                device=model_state[key].device,
                dtype=model_state[key].dtype,
            )
        )

        loaded_keys.append(key)

    if strict:

        current_lora_keys = [
            name
            for name, _ in model.named_parameters()
            if "lora" in name
        ]

        missing_keys = [
            key
            for key in current_lora_keys
            if key not in state_dict
        ]

        if len(missing_keys) > 0:
            raise KeyError(f"Missing LoRA keys: {missing_keys}")

    print("=" * 60)
    print("Loaded LoRA Weights")
    print("=" * 60)

    for key in loaded_keys:
        print(key)

    print("=" * 60)

    return model

def print_trainable_parameters(model):
    """
    打印可训练参数统计。
    """

    total_params = 0
    trainable_params = 0

    for param in model.parameters():

        num_params = param.numel()

        total_params += num_params

        if param.requires_grad:
            trainable_params += num_params

    print("=" * 60)
    print(f"Total Params:      {total_params:,}")
    print(f"Trainable Params:  {trainable_params:,}")

    if total_params > 0:

        ratio = 100 * trainable_params / total_params

        print(f"Trainable Ratio:   {ratio:.4f}%")

    print("=" * 60)