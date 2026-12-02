import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold


def prepare(archive, output, seed):
    rows, parents, pixel_groups = [], {}, {}
    with ZipFile(archive) as source:
        for name in sorted(source.namelist()):
            path = PurePosixPath(name)
            if path.suffix.lower() != '.png':
                continue
            if len(path.parts) < 4 or path.is_absolute() or '..' in path.parts:
                raise ValueError(f'Unexpected crop path in archive: {name}')
            material, old_split, label, filename = path.parts[-4:]
            if old_split not in {'train', 'val', 'test'} or label not in {
                f'{thickness}_{material}' for thickness in ('Few', 'Mono', 'Thick')
            }:
                raise ValueError(f'Unexpected crop class or split: {name}')
            parent = re.fullmatch(r'(.+)_ann\d+(?:\(\d+\))?\.png', filename, re.I)
            if parent is None:
                raise ValueError(f'Cannot infer parent from {name}')
            suffix = re.sub(r'^.*?_2F[0-9a-f-]{36}-', '', parent[1], flags=re.I)
            group = f'{material}/{suffix}'
            with Image.open(BytesIO(source.read(name))) as image:
                rgb = image.convert('RGB')
                digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            parents.setdefault(group, group)
            pixel_groups.setdefault(digest, []).append(group)
            rows.append((name, material, old_split, label, filename, group))

        def root(group):
            while parents[group] != group:
                group = parents[group]
            return group

        for groups in pixel_groups.values():
            first = root(groups[0])
            for group in groups[1:]:
                parents[root(group)] = first

        labels = np.array([row[3] for row in rows])
        groups = np.array([root(row[5]) for row in rows])
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = [held for _, held in splitter.split(np.zeros(len(rows)), labels, groups)]
        totals = Counter(labels)
        fold_counts = [Counter(labels[fold]) for fold in folds]
        candidates = []
        for val in range(5):
            for test in range(val + 1, 5):
                a, b = fold_counts[val], fold_counts[test]
                if all(min(a[k], b[k], n - a[k] - b[k]) > 0 for k, n in totals.items()):
                    cost = sum((a[k] / n - .2) ** 2 + (b[k] / n - .2) ** 2 for k, n in totals.items())
                    candidates.append((cost, val, test))
        if not candidates:
            raise ValueError('No candidate folds preserve every class in all three splits')
        _, val, test = min(candidates)
        splits = np.full(len(rows), 'train', dtype='<U5')
        splits[folds[val]], splits[folds[test]] = 'val', 'test'
        if any(len(set(splits[groups == g])) != 1 for g in set(groups)):
            raise RuntimeError('Split separated a source group')

        output.mkdir(parents=True, exist_ok=False)
        counts = defaultdict(Counter)
        used_paths = set()
        with (output / 'manifest.csv').open('w', newline='') as manifest:
            writer = csv.writer(manifest)
            writer.writerow(['path', 'source_image_id', 'original_archive_path'])
            for row, group, split in zip(rows, groups, splits):
                name, material, original_split, label, filename, _ = row
                relative = Path(material, split, label, filename)
                if relative in used_paths:
                    relative = relative.with_name(f'{original_split}_{filename}')
                if relative in used_paths:
                    raise ValueError(f'Destination collision for {name}')
                used_paths.add(relative)
                dest = output / 'crops' / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(source.read(name))
                writer.writerow([relative.as_posix(), group, name])
                counts[split][label] += 1
        summary = {'seed': seed, 'source_groups': len(set(groups)), 'counts': counts}
        (output / 'split_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    prepare(args.archive, args.output, args.seed)
