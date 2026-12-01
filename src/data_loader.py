import random
from pathlib import Path
import os
import pandas as pd


def load_dataset(root='.', way=5, shot=5, seed=42, episodes_per_epoch=10, eval_episodes=10, DATASETS=[], save_path=None, verbose=False):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset not found: {root}")
    records = []
    for dataset in DATASETS:
        ds_base = root / dataset
        ds_classes = sorted(os.listdir(ds_base))
        random.seed(seed)
        random.shuffle(ds_classes)
        ds_classes = ds_classes[:way]
        if verbose:
            print(ds_classes)
        needed_file_per_class = shot + episodes_per_epoch + eval_episodes
        for cls in ds_classes:
            cls_path = ds_base / cls
            cls_imgs = sorted(os.listdir(cls_path))
            random.shuffle(cls_imgs)
            cls_imgs = cls_imgs[:needed_file_per_class]
            if len(cls_imgs) < needed_file_per_class:
                print(f"Warning: {cls} has only {len(cls_imgs)} images, "f"needed {needed_file_per_class}") # Sanity check: warn if a class doesn't have enough images
            cls_shots = cls_imgs[:shot]
            cls_episodes_per_epoch = cls_imgs[shot : shot + episodes_per_epoch]
            cls_eval_episodes = cls_imgs[shot + episodes_per_epoch :]
            for split_name, files in [
                ("shot", cls_shots),
                ("episodes_per_epoch", cls_episodes_per_epoch),
                ("eval_episodes", cls_eval_episodes),
            ]:
                for fname in files:
                    records.append({
                        "dataset": dataset,
                        "class": cls,
                        "split": split_name,
                        "filename": fname,
                        "path": str(cls_path / fname),
                    })
    df = pd.DataFrame(records)
    if save_path is not None:
        df.to_csv(save_path, index=False)
        if verbose:
            print(f"Saved split index to {save_path}")
    return df

