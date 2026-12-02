"""Train CLIFF sequentially on source-grouped microscopy crops."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from cliff_head import CLIFHead
from continual_metrics import summarize_stages
from dataset import MaterialDataset, audit_split_manifest
from model import MATERIALS, SUPPORTED_ABLATIONS, class_indices, class_order, get_device, make_transforms, score_crops
from prompt import Prompt
from vision_transformer import vit_base_patch16_224


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class ReplayBuffer:
    def __init__(self, capacity_per_class):
        self.capacity = capacity_per_class
        self.examples = defaultdict(list)

    def insert(self, samples):
        for path, label in samples:
            entries = self.examples[label]
            if len(entries) < self.capacity:
                entries.append((path, label))
            elif random.random() < 0.1:
                entries[random.randint(0, len(entries) - 1)] = (path, label)

    def dataset(self, transform):
        return ReplayDataset([item for group in self.examples.values() for item in group], transform)


class ReplayDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def distillation_loss(student, teacher, temperature=3.0):
    return F.kl_div(
        F.log_softmax(student / temperature, dim=1),
        F.softmax(teacher / temperature, dim=1),
        reduction="batchmean",
    ) * temperature ** 2


def reference_snapshot(model, device):
    # The checkpoint-producing trainer used the default LayerNorm epsilon for the teacher.
    teacher = type(model)(patch_size=16, embed_dim=768, depth=12, num_heads=12,
                          mlp_ratio=4, qkv_bias=True, norm_layer=nn.LayerNorm)
    teacher.load_state_dict(model.state_dict())
    return teacher.to(device).eval().requires_grad_(False)


def stage_optimizer(backbone, head, prompt, stage):
    reference = stage == 0
    backbone.requires_grad_(reference)
    head.base_head.requires_grad_(reference)
    head.gate_proj.requires_grad_(reference)
    head.material_embedding.requires_grad_(not reference)
    for material_id, classifier in enumerate(head.material_fcs.values()):
        classifier.requires_grad_(not reference and material_id == stage)

    if reference:
        groups = [
            {"params": backbone.parameters(), "lr": 5e-6},
            {"params": head.base_head.parameters(), "lr": 5e-5},
            {"params": head.gate_proj.parameters(), "lr": 5e-5},
            {"params": prompt.parameters(), "lr": 1e-4},
        ]
    else:
        groups = [
            {"params": prompt.parameters(), "lr": 1e-4},
            {"params": head.material_fcs[f"material_{stage}"].parameters(), "lr": 5e-5},
            {"params": [head.material_embedding.weight], "lr": 1e-4},
        ]
    return torch.optim.Adam(groups)


def train_epoch(backbone, head, prompt, current, replay, teacher, optimizer, device,
                index, label_to_material, stage, ablation):
    backbone.train()
    head.train()
    prompt.train()
    active_prompt = None if ablation == "no-prompts" else prompt
    # Create both iterators before drawing either batch to preserve RNG order.
    current_batches = repeat_from(iter(current), current)
    replay_batches = repeat_from(iter(replay), replay) if replay is not None else None
    steps = max(len(current), len(replay) if replay is not None else 0)
    loss_sum = 0.0
    sample_count = 0
    params = [*backbone.parameters(), *prompt.parameters(), *head.parameters()]
    for _ in range(steps):
        optimizer.zero_grad()
        images, targets = next(current_batches)
        images, targets = images.to(device), targets.to(device)
        features = backbone(images, prompt=active_prompt)["pre_logits"]
        logits, similarities = head.logits_3M(features)
        loss = F.cross_entropy(logits[:, index], targets)
        if stage > 0:
            loss = loss + 0.1 * F.cross_entropy(similarities, label_to_material[targets])

        step_samples = targets.numel()
        if replay_batches is not None:
            stored, labels = next(replay_batches)
            stored, labels = stored.to(device), labels.to(device)
            stored_features = backbone(stored, prompt=active_prompt)["pre_logits"]
            stored_logits = head.logits_3M(stored_features)[0][:, index]
            loss = loss + F.cross_entropy(stored_logits, labels)
            if ablation != "no-kd":
                with torch.no_grad():
                    teacher_features = teacher(stored, prompt=active_prompt)["pre_logits"]
                    teacher_logits = head.logits_3M(teacher_features)[0][:, index]
                loss = loss + distillation_loss(stored_logits, teacher_logits)
            step_samples += labels.numel()

        loss.backward()
        embedding_grad = head.material_embedding.weight.grad
        if stage > 0 and embedding_grad is not None:
            embedding_grad[:stage].zero_()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        loss_sum += loss.item() * step_samples
        sample_count += step_samples
    return loss_sum / sample_count, steps


def repeat_from(initial, loader):
    yield from initial
    while True:
        yield from loader


@torch.inference_mode()
def evaluate_cliff(backbone, head, prompts, loaders, index, device):
    backbone.eval()
    head.eval()
    prompts.eval()
    row = []
    for loader in loaders:
        correct = 0
        for images, labels in loader:
            logits = score_crops(backbone, head, prompts, images.to(device), index)
            correct += (logits.argmax(1) == labels.to(device)).sum().item()
        row.append(100 * correct / len(loader.dataset))
    return row


def run(args):
    device = get_device(args.device)
    seed_everything(args.seed)
    audit_split_manifest(args.split_manifest, args.data_path, args.materials, "val")
    train_transform, eval_transform = make_transforms()
    loader_options = {"num_workers": args.num_workers, "pin_memory": device.type == "cuda"}
    backbone = vit_base_patch16_224(pretrained=True, weights=args.pretrained_weights).to(device)
    head = CLIFHead(backbone.embed_dim, init_materials=args.materials[:1],
                    add_base=args.ablation != "no-residual").to(device)
    prompts = nn.ModuleDict()
    buffer = ReplayBuffer(args.memory_size)
    teacher = None
    rows, updates = [], []
    for stage, material in enumerate(args.materials):
        print(f"Stage {stage + 1}/{len(args.materials)}: {material}", flush=True)
        head.ensure_material(material)
        prompt = Prompt(backbone.embed_dim).to(device)
        prompts[material] = prompt
        seen = args.materials[:stage + 1]
        class_map = {name: i for i, name in enumerate(class_order(seen))}
        index, label_to_material = class_indices(class_map, seen, device)
        data = MaterialDataset(args.data_path, [material], "train", class_map, train_transform)
        if len(data) == 0:
            raise ValueError(f"No training crops for {material}")
        current = DataLoader(data, batch_size=args.batch_size, shuffle=True, **loader_options)
        replay = None
        if args.ablation != "no-replay":
            buffer.insert(data.samples)
            if stage > 0:
                replay = DataLoader(buffer.dataset(train_transform), batch_size=args.batch_size // 2,
                                    shuffle=True, **loader_options)
        optimizer = stage_optimizer(backbone, head, prompt, stage)
        stage_updates = 0
        for epoch in range(args.epochs):
            loss, steps = train_epoch(backbone, head, prompt, current, replay, teacher,
                                      optimizer, device, index, label_to_material, stage, args.ablation)
            stage_updates += steps
            print(f"  Epoch {epoch + 1:02d}/{args.epochs:02d} | Train loss: {loss:.4f}", flush=True)
        if stage == 0:
            teacher = reference_snapshot(backbone, device)
        prompt.requires_grad_(False)
        torch.save({
            "backbone_state_dict": backbone.state_dict(),
            "clif_head_state_dict": head.state_dict(),
            "prompts_state_dict": {name: pool.state_dict() for name, pool in prompts.items()},
            "global_class_map": class_map,
            "seen_materials": seen,
            "ablation": args.ablation,
            "memory_size": args.memory_size,
            "seed": args.seed,
        }, args.output / f"stage-{stage + 1}.pth")

        loaders = []
        for name in seen:
            samples = MaterialDataset(args.data_path, [name], "val", class_map, eval_transform)
            if len(samples) == 0:
                raise ValueError(f"No validation crops for {name}")
            loaders.append(DataLoader(samples, batch_size=args.batch_size, **loader_options))
        active_pools = nn.ModuleDict() if args.ablation == "no-prompts" else prompts
        row = evaluate_cliff(backbone, head, active_pools, loaders, index, device)
        rows.append(row)
        updates.append(stage_updates)
        print(f"  Seen-material validation accuracy: {dict(zip(seen, row))}", flush=True)

    report = {
        "method": "cliff", "seed": args.seed, "split": "grouped validation",
        "materials": args.materials, "ablation": args.ablation, "memory_size": args.memory_size,
        "optimizer_updates_by_stage": updates, "image_only_accuracy_by_stage": rows,
        "metrics": summarize_stages(rows),
    }
    (args.output / "continual-metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--materials", nargs="+", choices=MATERIALS, default=list(MATERIALS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--memory-size", type=int, default=100)
    parser.add_argument("--ablation", choices=SUPPORTED_ABLATIONS)
    parser.add_argument("--pretrained-weights", type=Path)
    args = parser.parse_args()
    if len(set(args.materials)) != len(args.materials) or len(args.materials) < 2:
        parser.error("choose at least two distinct materials")
    if min(args.epochs, args.memory_size) < 1 or args.batch_size < 2 or args.num_workers < 0:
        parser.error("epochs and memory size must be positive, batch size at least two, and workers nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    run(args)
