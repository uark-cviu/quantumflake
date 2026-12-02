"""Evaluate all stage checkpoints on grouped validation or test crops."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from continual_metrics import summarize_stages
from dataset import MaterialDataset, audit_split_manifest
from inference import load_cliff
from main import evaluate_cliff
from model import MATERIALS, SUPPORTED_ABLATIONS, THICKNESS, class_indices, class_order, get_device, make_transforms
from run_baselines import METHODS, Baseline, evaluate_stage
from vision_transformer import vit_base_patch16_224


def checkpoint_path(run, method, stage, stage_count):
    path = run / f"stage-{stage}.pth"
    if method == "cliff" and stage == stage_count and not path.is_file():
        return run / "original.pth"
    return path


def make_loaders(args, materials, class_map, transform, device):
    loaders = []
    for material in materials:
        samples = MaterialDataset(args.data_path, [material], args.split, class_map, transform)
        if len(samples) == 0:
            raise ValueError(f"No {args.split} crops for {material}")
        loaders.append(DataLoader(samples, batch_size=args.batch_size, num_workers=args.num_workers,
                                  pin_memory=device.type == "cuda"))
    return loaders


def evaluate(args):
    device = get_device(args.device)
    audit_split_manifest(args.split_manifest, args.data_path, args.materials, args.split)
    _, transform = make_transforms()
    rows = []
    for stage, _ in enumerate(args.materials, 1):
        materials = args.materials[:stage]
        path = checkpoint_path(args.run, args.method, stage, len(args.materials))
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("seed", args.seed) != args.seed:
            raise ValueError(f"Seed differs in {path}")

        if args.method == "cliff":
            if checkpoint["seen_materials"] != materials:
                raise ValueError(f"Material order differs in {path}")
            class_map = checkpoint["global_class_map"]
            backbone, head, prompts = load_cliff(checkpoint, device, args.ablation)
            index, _ = class_indices(class_map, materials, device)
            loaders = make_loaders(args, materials, class_map, transform, device)
            row = evaluate_cliff(backbone, head, prompts, loaders, index, device)
            del backbone, head, prompts
        else:
            class_map = {label: i for i, label in enumerate(class_order(args.materials))}
            if (checkpoint["method"] != args.method or checkpoint["materials"] != materials
                    or checkpoint["class_map"] != class_map):
                raise ValueError(f"Baseline configuration differs in {path}")
            model = Baseline(vit_base_patch16_224(), len(class_map), args.method).to(device)
            model.load_state_dict(checkpoint["model"])
            loaders = make_loaders(args, materials, class_map, transform, device)
            row = evaluate_stage(model, loaders, stage * len(THICKNESS), device)
            del model

        rows.append(row)
        print(f"Stage {stage}: {dict(zip(materials, row))}", flush=True)
    return {
        "method": args.method, "seed": args.seed,
        "split": "grouped validation" if args.split == "val" else "grouped test",
        "materials": args.materials, "image_only_accuracy_by_stage": rows,
        "metrics": summarize_stages(rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("cliff", *METHODS))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--materials", nargs="+", choices=MATERIALS, default=list(MATERIALS))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--ablation", choices=SUPPORTED_ABLATIONS, help="For older CLIFF checkpoints")
    args = parser.parse_args()
    if len(args.materials) < 2 or len(set(args.materials)) != len(args.materials):
        parser.error("choose at least two distinct materials")
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch size must be positive and workers nonnegative")
    if args.ablation and args.method != "cliff":
        parser.error("--ablation requires the cliff method")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    report = evaluate(args)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps(report["metrics"], indent=2))
