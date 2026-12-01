import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from src.data_loader import load_dataset
from src.AGfsl import AGFSLGCNClassifier


DATASETS = (
    "cub2002011",
    # "cell-images-for-detecting-malaria",
    # "crop-disease-detection-dataset",
    # "eurosat-dataset",
    # "skin-cancer9-classesisic",
)

DEFAULT_ROOT = "./"


def arguments():
    p = argparse.ArgumentParser(
        description="Train and evaluate the AGFSL image-graph classifier"
    )

    p.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    p.add_argument("--way", type=int, default=5)
    p.add_argument(
        "--shots", type=int, nargs="+", default=[5],
        help="Support images per class",
    )
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--episodes-per-epoch", type=int, default=25)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--query-batch-size", type=int, default=16,
        help="Number of query images per optimization step",
    )
    p.add_argument("--output-dir", type=Path, default=Path("agfsl_runs"))
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--num-workers", type=int, default=0)

    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


class ImagePathDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image = Image.open(row["path"]).convert("RGB")
        return self.transform(image), index


def make_loader(df, transform, batch_size, shuffle, num_workers):
    dataset = ImagePathDataset(df, transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def prepare_dataset_splits(
    data_root, dataset_name, way, shot, seed, episodes_per_epoch, eval_episodes
):
    """Return support, training-query, and evaluation-query DataFrames.

    Return None if the selected dataset has no images.
    """
    df = load_dataset(
        root=data_root,
        way=way,
        shot=shot,
        seed=seed,
        episodes_per_epoch=episodes_per_epoch,
        eval_episodes=eval_episodes,
        DATASETS=[dataset_name],
        save_path=None,
        verbose=False,
    )
    if df.empty:
        return None

    support_df = df[df["split"] == "shot"].copy()
    query_df = df[df["split"] == "episodes_per_epoch"].copy()
    eval_df = df[df["split"] == "eval_episodes"].copy()

    support_classes = set(support_df["class"].unique())
    query_classes = set(query_df["class"].unique())
    eval_classes = set(eval_df["class"].unique())

    if not (support_classes == query_classes == eval_classes):
        raise ValueError(
            "Support, query, and evaluation class sets do not match."
        )

    return support_df, query_df, eval_df


def label_queries(support_df, query_df):
    """Assign consistent n-way labels from sorted support class names."""
    classes = sorted(support_df["class"].unique())
    class_to_label = {name: index for index, name in enumerate(classes)}
    labels = query_df["class"].map(class_to_label)
    if labels.isna().any():
        raise ValueError("Query samples contain classes not present in support.")
    return torch.tensor(labels.to_numpy(dtype=int), dtype=torch.long)


def train_one_epoch(
    model, support_df, query_df, optimizer, device, query_batch_size,
    num_workers, epoch,
):
    model.train()
    support_loader = make_loader(
        support_df, model.preprocess, len(support_df), False, num_workers
    )
    query_loader = make_loader(
        query_df, model.preprocess, query_batch_size, True, num_workers
    )
    support_labels = label_queries(support_df, support_df).to(device)
    query_labels = label_queries(support_df, query_df).to(device)
    total_loss = 0.0
    total_correct = 0
    total_queries = 0

    for query_images, indices in query_loader:
        support_images, _ = next(iter(support_loader))
        images = torch.cat((support_images, query_images), dim=0).to(device)
        batch_labels = query_labels[indices.to(device)]
        optimizer.zero_grad()
        _, logits = model(images)
        # Both labelled support and query images supervise the n-way head;
        # accuracy is measured on queries only.
        loss = torch.nn.functional.cross_entropy(
            logits, torch.cat((support_labels, batch_labels))
        )
        loss.backward()
        optimizer.step()

        predictions = logits[len(support_df):].argmax(dim=1)
        total_correct += (predictions == batch_labels).sum().item()
        total_queries += len(batch_labels)
        total_loss += loss.item() * len(batch_labels)

    if total_queries == 0:
        raise ValueError("Training query set is empty.")
    avg_loss = total_loss / total_queries
    accuracy = total_correct / total_queries
    print(f"Epoch {epoch:03d} | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f}")
    return avg_loss, accuracy


def evaluate(model, support_df, eval_df, device, query_batch_size, num_workers):
    model.eval()
    support_loader = make_loader(
        support_df, model.preprocess, len(support_df), False, num_workers
    )
    eval_loader = make_loader(
        eval_df, model.preprocess, query_batch_size, False, num_workers
    )
    labels = label_queries(support_df, eval_df).to(device)
    total_correct = 0
    total_queries = 0

    with torch.no_grad():
        support_images, _ = next(iter(support_loader))
        for query_images, indices in eval_loader:
            images = torch.cat((support_images, query_images), dim=0).to(device)
            _, logits = model(images)
            predictions = logits[len(support_df):].argmax(dim=1)
            batch_labels = labels[indices.to(device)]
            total_correct += (predictions == batch_labels).sum().item()
            total_queries += len(batch_labels)

    if total_queries == 0:
        raise ValueError("Evaluation query set is empty.")
    accuracy = total_correct / total_queries
    print(f"Evaluation Accuracy: {accuracy:.4f}")
    return accuracy


def main():
    args = arguments()
    set_seed(args.seed)
    device = get_device(args.device)
    print("Device:", device)
    selected_datasets = DATASETS if args.dataset == "all" else (args.dataset,)

    for dataset_name in selected_datasets:
        for shot in args.shots:
            print(f"Dataset: {dataset_name} | Way: {args.way} | Shot: {shot}")
            splits = prepare_dataset_splits(
                args.data_root, dataset_name, args.way, shot, args.seed,
                args.episodes_per_epoch, args.eval_episodes,
            )
            if splits is None:
                print(f"No data found for {dataset_name}. Skipping.")
                continue
            support_df, query_df, eval_df = splits
            if support_df["class"].nunique() != args.way:
                raise ValueError("Dataset has fewer classes than --way.")

            # A new head is needed whenever the n-way class mapping changes.
            model = AGFSLGCNClassifier(
                way=args.way, device=device, pretrained=not args.no_pretrained
            )
            optimizer = torch.optim.Adam(
                (p for p in model.parameters() if p.requires_grad), lr=args.lr
            )
            for epoch in range(1, args.epochs + 1):
                train_one_epoch(
                    model, support_df, query_df, optimizer, device,
                    args.query_batch_size, args.num_workers, epoch,
                )
            accuracy = evaluate(
                model, support_df, eval_df, device,
                args.query_batch_size, args.num_workers,
            )
            args.output_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = args.output_dir / f"{dataset_name}_{shot}shot.pth"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "dataset": dataset_name,
                    "shot": shot,
                    "way": args.way,
                    "eval_accuracy": accuracy,
                    "seed": args.seed,
                },
                checkpoint_path,
            )
            print(f"Checkpoint saved: {checkpoint_path}")


if __name__ == "__main__":
    main()
