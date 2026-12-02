"""Predict the material and thickness of a single optical microscopy crop."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from cliff_head import CLIFHead
from model import class_indices, get_device, make_transforms, score_crops
from prompt import Prompt
from vision_transformer import vit_base_patch16_224


def load_cliff(checkpoint, device, ablation=None):
    materials = checkpoint["seen_materials"]
    ablation = checkpoint.get("ablation", ablation)
    model = vit_base_patch16_224()
    model.load_state_dict(checkpoint["backbone_state_dict"])
    head = CLIFHead(model.embed_dim, init_materials=materials, add_base=ablation != "no-residual")
    head.load_state_dict(checkpoint["clif_head_state_dict"])
    prompts = nn.ModuleDict()
    if ablation != "no-prompts":
        for material in materials:
            prompt = Prompt(model.embed_dim)
            prompt.load_state_dict(checkpoint["prompts_state_dict"][material])
            prompts[material] = prompt
    return model.to(device).eval(), head.to(device).eval(), prompts.to(device).eval()


@torch.inference_mode()
def predict(checkpoint_path, image_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    backbone, head, prompts = load_cliff(checkpoint, device)
    class_map = checkpoint["global_class_map"]
    index, _ = class_indices(class_map, checkpoint["seen_materials"], device)
    _, transform = make_transforms()
    with Image.open(image_path) as image:
        crop = transform(image.convert("RGB")).unsqueeze(0).to(device)
    prediction = score_crops(backbone, head, prompts, crop, index).argmax(1).item()
    label = next(label for label, class_id in class_map.items() if class_id == prediction)
    thickness, material = label.split("_", 1)
    return {"material": material, "thickness": thickness, "class": label}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("crop", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(predict(args.checkpoint, args.crop, get_device(args.device)), indent=2))
