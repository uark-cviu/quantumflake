"""Shared model configuration and image-only CLIFF scoring."""

import torch
from torchvision import transforms

MATERIALS = ("BN", "Graphene", "MoS2", "WTe2")
THICKNESS = ("Few", "Mono", "Thick")
SUPPORTED_ABLATIONS = ("no-kd", "no-replay", "no-prompts", "no-residual")


def make_transforms():
    resize = transforms.Resize((224, 224))
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train = transforms.Compose([
        resize,
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.3),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        normalize,
    ])
    evaluate = transforms.Compose([resize, transforms.ToTensor(), normalize])
    return train, evaluate


def class_order(materials):
    return [f"{thickness}_{material}" for material in materials for thickness in THICKNESS]


def class_indices(class_map, materials, device):
    order = {label: i for i, label in enumerate(class_order(materials))}
    if set(class_map) != set(order) or set(class_map.values()) != set(range(len(order))):
        raise ValueError("Checkpoint labels do not match the seen materials")
    labels = sorted(class_map, key=class_map.get)
    index = torch.tensor([order[label] for label in labels], device=device)
    return index, index // len(THICKNESS)


def score_crops(backbone, head, prompts, images, index):
    """Score all seen material–thickness pairs without a material input."""
    if not prompts:
        logits, _ = head.logits_3M(backbone(images)["pre_logits"])
        return logits[:, index]

    patches = backbone.patch_embed(images)
    blocks = []
    for material_id, prompt in enumerate(prompts.values()):
        features = backbone.forward_patches(patches, prompt)["pre_logits"]
        blocks.append(head.material_logits(features, material_id))
    return torch.cat(blocks, dim=1)[:, index]


def get_device(value):
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Pass --device cpu to use the CPU.")
    return device
