import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


def audit_split_manifest(manifest_path, root_dir, materials, eval_split):
    root = Path(root_dir)
    expected = set()
    splits = {'train', 'val', eval_split}
    for material in materials:
        for split in sorted(splits):
            classes = {f'{thickness}_{material}': i
                       for i, thickness in enumerate(('Few', 'Mono', 'Thick'))}
            dataset = MaterialDataset(root, [material], split, classes)
            expected.update(Path(path).relative_to(root).as_posix() for path, _ in dataset.samples)

    required = {'path', 'source_image_id'}
    group_fields = ('source_image_id', 'sample_id', 'substrate_region_id', 'batch_id')
    group_splits = {}
    seen = set()
    with open(manifest_path, newline='') as source:
        reader = csv.DictReader(source)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Split manifest requires path and source_image_id columns')
        for row in reader:
            path = Path((row['path'] or '').strip()).as_posix()
            parts = Path(path).parts
            if len(parts) != 4 or parts[0] not in materials or parts[1] not in splits:
                continue
            if path not in expected:
                raise ValueError(f'Manifest lists a crop absent from the data root: {path}')
            if path in seen:
                raise ValueError(f'Duplicate manifest row for {path}')
            seen.add(path)
            if not (row['source_image_id'] or '').strip():
                raise ValueError(f'Missing source_image_id for {path}')
            split = Path(path).parts[1]
            groups = [(field, (row.get(field) or '').strip()) for field in group_fields]
            groups.append(('resolved_path', str((root / path).resolve())))
            for field, group in groups:
                if group and group_splits.setdefault((field, group), split) != split:
                    raise ValueError(f'{field} {group!r} appears in multiple splits')
    missing = expected - seen
    if missing:
        raise ValueError(f'Manifest is missing {len(missing)} crops, including {min(missing)}')
    print(f'Audited split provenance for {len(seen)} crops')


class MaterialDataset(Dataset):
    def __init__(self, root_dir: str, materials: List[str], split: str,
                 class_to_idx: Dict[str, int], transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []
        self.class_to_idx = class_to_idx
        self.classes = sorted(self.class_to_idx.keys())

        mats = sorted(materials)
        for material in mats:
            material_path = os.path.join(self.root_dir, material, split)
            if not os.path.isdir(material_path):
                print(f"Warning: Directory not found for {material} in split {split}")
                continue

            for class_name in sorted(os.listdir(material_path)):
                if class_name in self.class_to_idx:
                    class_path = os.path.join(material_path, class_name)
                    if os.path.isdir(class_path):
                        for img_name in sorted(os.listdir(class_path)):
                            img_path = os.path.join(class_path, img_name)
                            if Path(img_path).suffix.lower() in IMAGE_EXTENSIONS and os.path.isfile(img_path):
                                self.samples.append((img_path, self.class_to_idx[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as source:
            image = source.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
