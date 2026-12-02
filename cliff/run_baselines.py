"""Run grouped, image-only continual-learning baselines on the CLIFF split."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from continual_metrics import summarize_stages
from dataset import MaterialDataset, audit_split_manifest
from main import seed_everything
from model import MATERIALS, THICKNESS, class_order, get_device, make_transforms
from vision_transformer import vit_base_patch16_224

METHODS = ("finetune", "l2p")


class L2PPool(nn.Module):
    def __init__(self, width, pool_size=10, prompt_length=10, top_k=4):
        super().__init__()
        self.top_k = top_k
        self.token_count = top_k * prompt_length
        self.tokens = nn.Parameter(torch.empty(pool_size, prompt_length, width).uniform_(0, 0.01))
        self.keys = nn.Parameter(torch.empty(pool_size, width).uniform_(0, 0.01))

    def forward(self, patches, query):
        similarities = F.normalize(query, dim=-1) @ F.normalize(self.keys, dim=-1).T
        scores, selected = similarities.topk(self.top_k, dim=1)
        tokens = self.tokens[selected].flatten(1, 2)
        return {
            "prompted_embedding": torch.cat((tokens, patches), dim=1),
            "top_k_sim": scores,
        }


class Baseline(nn.Module):
    def __init__(self, backbone, class_count, method):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, class_count)
        self.pool = L2PPool(backbone.embed_dim) if method == "l2p" else None
        if self.pool is not None:
            self.backbone.requires_grad_(False)

    def forward(self, images):
        if self.pool is None:
            return self.head(self.backbone(images)["pre_logits"]), None
        self.backbone.eval()
        with torch.no_grad():
            patches = self.backbone.patch_embed(images)
            query = self.backbone.forward_patches(patches)["pre_logits"]
        prompted = self.backbone.forward_patches(patches, lambda x: self.pool(x, query))
        features = prompted["x"][:, 1:1 + self.pool.token_count].mean(dim=1)
        return self.head(features), prompted["prompt_similarity"] * self.pool.top_k


def train_epoch(model, optimizer, current, start, stop, device):
    model.train()
    loss_sum = 0.0
    for images, labels in current:
        optimizer.zero_grad(set_to_none=True)
        logits, similarity = model(images.to(device, non_blocking=True))
        labels = labels.to(device, non_blocking=True)
        if similarity is None:
            loss = F.cross_entropy(logits[:, :stop], labels)
        else:
            # L2P uses the current-class mask at training and all seen classes at evaluation.
            loss = F.cross_entropy(logits[:, start:stop], labels - start) - similarity
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += loss.item()
    return loss_sum / len(current), len(current)


@torch.inference_mode()
def evaluate_stage(model, loaders, stop, device):
    model.eval()
    row = []
    for loader in loaders:
        correct = 0
        for images, targets in loader:
            logits, _ = model(images.to(device, non_blocking=True))
            predicted = logits[:, :stop].argmax(dim=1)
            correct += (predicted == targets.to(device, non_blocking=True)).sum().item()
        row.append(100 * correct / len(loader.dataset))
    return row


def run(args, backbone_factory=vit_base_patch16_224):
    device = get_device(args.device)
    seed_everything(args.seed)
    audit_split_manifest(args.split_manifest, args.data_path, args.materials, args.eval_split)
    train_transform, eval_transform = make_transforms()
    class_names = class_order(args.materials)
    class_map = {name: idx for idx, name in enumerate(class_names)}
    model = Baseline(backbone_factory(pretrained=True, weights=args.pretrained_weights), len(class_map), args.method).to(device)
    loader_options = {"num_workers": args.num_workers, "pin_memory": device.type == "cuda"}
    rows, updates, evaluations = [], [], []

    for stage, material in enumerate(args.materials):
        print(f"Stage {stage + 1}/{len(args.materials)}: {material}", flush=True)
        train = MaterialDataset(args.data_path, [material], "train", class_map, train_transform)
        validation = MaterialDataset(args.data_path, [material], args.eval_split, class_map, eval_transform)
        if not train or not validation:
            raise ValueError(f"Missing training or {args.eval_split} crops for {material}")
        evaluations.append(DataLoader(validation, batch_size=args.batch_size, **loader_options))
        current = DataLoader(train, batch_size=args.batch_size, shuffle=True, **loader_options)
        if model.pool is None:
            groups = [{"params": model.backbone.parameters(), "lr": 5e-6},
                      {"params": model.head.parameters(), "lr": 5e-5}]
        else:
            groups = [{"params": model.pool.parameters()}, {"params": model.head.parameters()}]
        optimizer = torch.optim.Adam(groups, lr=args.l2p_lr)
        start = stage * len(THICKNESS)
        stop = start + len(THICKNESS)
        stage_updates = 0
        for epoch in range(args.epochs):
            loss, steps = train_epoch(model, optimizer, current, start, stop, device)
            stage_updates += steps
            print(f"  Epoch {epoch + 1:02d}/{args.epochs:02d} | Train loss: {loss:.4f}", flush=True)
        row = evaluate_stage(model, evaluations, stop, device)
        rows.append(row)
        updates.append(stage_updates)
        print(f"  Seen-material {args.eval_split} accuracy: {dict(zip(args.materials, row))}", flush=True)
        torch.save({"model": model.state_dict(), "method": args.method,
                    "materials": args.materials[:stage + 1], "class_map": class_map, "seed": args.seed},
                   args.output / f"stage-{stage + 1}.pth")

    report = {
        "method": args.method,
        "seed": args.seed,
        "split": f"grouped {'validation' if args.eval_split == 'val' else 'test'}",
        "materials": args.materials,
        "optimizer_updates_by_stage": updates,
        "image_only_accuracy_by_stage": rows,
        "metrics": summarize_stages(rows),
    }
    (args.output / "continual-metrics.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--materials", nargs="+", choices=MATERIALS, default=list(MATERIALS))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pretrained-weights", type=Path)
    parser.set_defaults(eval_split="val")
    parser.add_argument("--l2p-lr", type=float, default=0.03)
    args = parser.parse_args()
    if len(set(args.materials)) != len(args.materials) or len(args.materials) < 2:
        parser.error("choose at least two distinct materials")
    if min(args.epochs, args.batch_size) < 1 or args.l2p_lr <= 0 or args.num_workers < 0:
        parser.error("epochs, batch size, and learning rate must be positive and workers nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    run(args)
