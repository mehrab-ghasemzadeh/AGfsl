import argparse
import csv
import os
import tempfile
from pathlib import Path

COLUMNS = ['image_path', 'image_name', 'label', 'label_id', 'file_size_bytes', 'dataset_name']
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff', '.gif'}


def update_manifest(root, dataset, dry_run=False):
    manifest = root / f'{dataset.name}.csv'
    old = {}
    ids = {}
    folders = {}
    if manifest.exists():
        with manifest.open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            if not set(COLUMNS).issubset(reader.fieldnames or []):
                raise ValueError(f'Unexpected columns in {manifest}')
            for row in reader:
                p = Path(row['image_path'].replace('\\', '/'))
                parts = p.parts
                if dataset.name in parts:
                    p = Path(*parts[parts.index(dataset.name):])
                elif not p.is_absolute():
                    p = Path(dataset.name) / p
                key = p.as_posix()
                label = row['label']
                label_id = int(row['label_id'])
                if label in ids and ids[label] != label_id:
                    raise ValueError(f'Conflicting IDs for {label!r}')
                ids[label] = label_id
                old[key] = row
                folders.setdefault(p.parent.as_posix(), set()).add(label)
    if len(set(ids.values())) != len(ids):
        raise ValueError(f'Duplicate class IDs in {manifest}')
    rows = []
    for p in sorted(dataset.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
            continue
        key = p.relative_to(root).as_posix()
        if key in old:
            label = old[key]['label']
        else:
            known = folders.get(Path(key).parent.as_posix(), set())
            if len(known) > 1:
                raise ValueError(f'Ambiguous label for new image {key}')
            if known:
                label = next(iter(known))
            elif p.parent == dataset:
                raise ValueError(f'Cannot infer class for {key}; image is at dataset root')
            else:
                label = p.parent.name
        if label not in ids:
            ids[label] = max(ids.values(), default=-1) + 1
        rows.append(dict(image_path=key, image_name=p.name, label=label,
                         label_id=ids[label], file_size_bytes=p.stat().st_size,
                         dataset_name=dataset.name))
    if not rows:
        raise ValueError(f'No images found in {dataset}; manifest left unchanged')
    new_keys = {r['image_path'] for r in rows}
    print(f'{dataset.name}: {len(rows)} images, {len(set(r["label"] for r in rows))} classes, '
          f'{len(new_keys - old.keys())} added, {len(old.keys() - new_keys)} removed')
    if dry_run:
        return
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', newline='', encoding='utf-8', dir=root, delete=False) as f:
            temp = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, manifest)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def main():
    parser = argparse.ArgumentParser(description='Update dataset CSV manifests')
    parser.add_argument('--root', type=Path, default=Path('datasets'))
    parser.add_argument('--dataset', help='Update only this dataset directory')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f'Dataset root not found: {root}')
    datasets = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith('.') and (args.dataset is None or p.name == args.dataset))
    if not datasets:
        parser.error('No matching dataset directories found')
    failed = False
    for dataset in datasets:
        try:
            update_manifest(root, dataset, args.dry_run)
        except (OSError, ValueError) as exc:
            print(f'ERROR: {dataset.name}: {exc}')
            failed = True
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()