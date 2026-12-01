"""Episodic few-shot classification using rn.py's attention features and a 2-layer GCN.

Each episode contains K * N labeled support images and ONE unlabeled query image.
The query is added to the support graph; only its prediction contributes to loss.
Labels are local to the episode, so no global classifier over datasets is needed.

Example:
    python fewshot_gcn.py --dataset all --shots 1 5 --epochs 10
    python fewshot_gcn.py --dataset cub2002011 --shots 5 --no-pretrained

Splits are image-disjoint, not class-disjoint: this measures few-shot adaptation
within each dataset, NOT generalization to unseen classes. The two-class malaria
set uses 2-way 1-shot and 2-way 5-shot episodes, even with --dataset all; other
sets use --way and --shots. Training completes every epoch for one shot count
before moving to the next shot count, then to the next dataset.
"""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.feature_extraction import create_feature_extractor


DATASETS = (
    "cell-images-for-detecting-malaria",
    "crop-disease-detection-dataset",
    "cub2002011",
    "eurosat-dataset",
    "skin-cancer9-classesisic",
)
DEFAULT_ROOT = "/home/mehrab/work/thesis/datasets/org"


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    p.add_argument("--way", type=int, default=5, help="Classes per episode for non-malaria datasets")
    p.add_argument("--shots", type=int, nargs="+", default=[1, 5],
                   help="Shot counts for non-malaria datasets, trained in ascending order (malaria always uses 1 and 5)")
    p.add_argument("--epochs", type=int, default=10, help="Epochs per dataset and shot count")
    p.add_argument("--episodes-per-epoch", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=30, help="Episodes per dataset and shot count")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--diagnostics", action="store_true", help="Report graph and prediction diagnostics on validation")
    p.add_argument("--output-dir", type=Path, default=Path("fewshot_gcn_runs"))
    p.add_argument("--no-pretrained", action="store_true", help="Avoid downloading ImageNet weights")
    p.add_argument("--train-backbone", action="store_true", help="Fine-tune ResNet18 (uses more memory)")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p.parse_args()


def split_images(root, way, max_shot, seed):
    """Make per-class 60/20/20 image-disjoint train/val/test splits."""
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset not found: {root}")
    folder = ImageFolder(root)
    groups = {i: [] for i in range(len(folder.classes))}
    for path, label in folder.samples:
        groups[label].append(path)
    rng = random.Random(seed)
    splits = {name: {} for name in ("train", "val", "test")}
    for label, paths in groups.items():
        paths = sorted(paths)
        rng.shuffle(paths)
        n_train = int(0.6 * len(paths))
        n_val = int(0.2 * len(paths))
        chunks = (paths[:n_train], paths[n_train:n_train + n_val], paths[n_train + n_val:])
        # All requested shot sizes must be viable in all three splits.
        if min(map(len, chunks)) < max_shot + 1:
            continue
        for name, chunk in zip(splits, chunks):
            splits[name][label] = chunk
    if len(splits["train"]) < way:
        raise ValueError(
            f"{root.name}: only {len(splits['train'])} eligible classes; "
            f"need {way} classes with at least {max_shot + 1} images in each split"
        )
    print(f"{root.name}: {len(folder.classes)} classes, {len(splits['train'])} eligible for {way}-way {max_shot}-shot")
    return splits


def load_rgb_image(path):
    """Load ordinary images or render Sentinel-2 multispectral TIFFs as RGB."""
    if Path(path).suffix.lower() not in (".tif", ".tiff"):
        with Image.open(path) as image:
            return image.convert("RGB")

    try:
        import tifffile
    except ImportError as exc:
        raise ImportError("TIFF images require tifffile; install it with `pip install tifffile`") from exc

    bands = tifffile.imread(path)
    if bands.ndim != 3:
        raise ValueError(f"Expected a 3D RGB or multispectral TIFF, got {bands.shape}: {path}")
    if bands.shape[-1] == 13:
        # Sentinel-2 band order: B01, B02 (blue), B03 (green), B04 (red), ...
        rgb = bands[..., [3, 2, 1]]
    elif bands.shape[0] == 13:
        rgb = bands[[3, 2, 1], ...].transpose(1, 2, 0)
    elif bands.shape[-1] == 3:
        rgb = bands
    elif bands.shape[0] == 3:
        rgb = bands.transpose(1, 2, 0)
    else:
        raise ValueError(f"Expected 3 or 13 bands in TIFF, got {bands.shape}: {path}")

    if rgb.dtype != np.uint8:
        # Reflectance TIFFs are usually 16-bit; scale each visible band for ImageNet preprocessing.
        low, high = np.percentile(rgb, (2, 98), axis=(0, 1), keepdims=True)
        rgb = (np.clip((rgb.astype(np.float32) - low) / np.maximum(high - low, 1e-6), 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(np.ascontiguousarray(rgb))


def make_episode(split, way, shot, rng, transform):
    """Return support/query images, support's local labels, and query's local label."""
    chosen = rng.sample(sorted(split), way)
    query_label = rng.randrange(way)
    support = []
    query_path = None
    for local_label, dataset_label in enumerate(chosen):
        paths = rng.sample(split[dataset_label], shot + (local_label == query_label))
        support.extend((path, local_label) for path in paths[:shot])
        if local_label == query_label:
            query_path = paths[-1]
    rng.shuffle(support)
    paths = [path for path, _ in support] + [query_path]
    images = []
    for path in paths:
        images.append(transform(load_rgb_image(path)))
    return torch.stack(images), torch.tensor([label for _, label in support]), query_label


def sinusoidal_2d(channels, height, width, device, dtype):
    """Fixed encoding matching rn.py: (1, C, H, W)."""
    if channels % 4:
        raise ValueError("Positional encoding requires a multiple of four channels")
    ys = torch.arange(height, device=device, dtype=dtype)[:, None].expand(height, width)
    xs = torch.arange(width, device=device, dtype=dtype)[None, :].expand(height, width)
    quarter = channels // 4
    scale = torch.exp(torch.arange(quarter, device=device, dtype=dtype) * (-math.log(10000) / quarter))
    encoding = torch.cat([
        torch.sin(ys[..., None] * scale), torch.cos(ys[..., None] * scale),
        torch.sin(xs[..., None] * scale), torch.cos(xs[..., None] * scale),
    ], dim=-1)
    return encoding.permute(2, 0, 1).unsqueeze(0)


class AttentionFeatures(nn.Module):
    """ResNet18 layer2/3/4 -> 7x7 PE -> 512-d tokens -> self-attention -> GAP."""

    def __init__(self, pretrained=True, train_backbone=False):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = create_feature_extractor(
            resnet18(weights=weights), return_nodes={"layer2": "R1", "layer3": "R2", "layer4": "R3"}
        )
        self.train_backbone = train_backbone
        if not train_backbone:
            self.backbone.requires_grad_(False)
        self.pool = nn.AdaptiveAvgPool2d((7, 7))
        self.projections = nn.ModuleList([nn.Linear(c, 512) for c in (128, 256, 512)])
        self.fusion = nn.Linear(512, 512, bias=False)

    def train(self, mode=True):
        super().train(mode)
        if not self.train_backbone:
            self.backbone.eval()  # Keep frozen batch-normalization statistics fixed.
        return self

    def forward(self, images, return_backbone=False):
        if self.train_backbone:
            maps = self.backbone(images)
        else:
            with torch.no_grad():
                maps = self.backbone(images)
        # Keep layer4 features for the prototype skip path and diagnostic baseline.
        backbone_embeddings = self.pool(maps["R3"]).mean(dim=(2, 3)) if return_backbone else None
        tokens = []
        for feature, projection in zip(maps.values(), self.projections):
            feature = self.pool(feature)
            feature = feature + sinusoidal_2d(feature.shape[1], 7, 7, feature.device, feature.dtype)
            tokens.append(projection(feature.permute(0, 2, 3, 1).reshape(images.size(0), 49, -1)))
        x = self.fusion(torch.cat(tokens, dim=1))  # (images, 147, 512)
        # Identical unparameterized scaled dot-product self-attention to rn.py.
        weights = torch.softmax(x @ x.transpose(-2, -1) / math.sqrt(512), dim=-1)
        attended = weights @ x + x
        embeddings = attended.mean(dim=1)  # one 512-d node per image
        return (embeddings, backbone_embeddings) if return_backbone else embeddings


def dense_adjacency(embeddings, temperature=10.0):
    """Fully connected, cosine-weighted graph with a contrastive affinity kernel."""
    if embeddings.size(0) < 2:
        raise ValueError("At least two image nodes are required")
    if temperature <= 0:
        raise ValueError("Graph temperature must be positive")
    normalized = F.normalize(embeddings, dim=1)
    cosine = normalized @ normalized.T
    # Self-similarity is 1, so exp remains <= 1 (and numerically stable).
    # The floor preserves a connection even between opposite embeddings.
    edges = 0.001 + 0.999 * torch.exp(temperature * (cosine.clamp(max=1) - 1))
    edges.fill_diagonal_(1)
    return edges


def normalize_adjacency(adjacency):
    """Symmetric degree normalization for GCN message passing (D^-1/2 A D^-1/2)."""
    inverse_sqrt = adjacency.sum(dim=1).clamp_min(1e-12).rsqrt()
    return inverse_sqrt[:, None] * adjacency * inverse_sqrt[None, :]


class FewShotGCN(nn.Module):
    def __init__(self, way=5, pretrained=True, train_backbone=False):
        super().__init__()
        self.way = way
        self.encoder = AttentionFeatures(pretrained, train_backbone)
        # Share GCN weights across candidate classes, preserving equivariance
        # to permutations of the episode's arbitrary class identifiers.
        self.gcn1 = nn.Linear(2050, 128)
        self.gcn2 = nn.Linear(128, 128)
        self.readout = nn.Linear(129, 1, bias=False)
        with torch.no_grad():
            self.readout.weight[:, :-1].normal_(std=0.01)
            self.readout.weight[:, -1] = 10.0  # Start from graph label evidence.

    def forward(self, images, support_labels, diagnostics=False):
        if images.size(0) != support_labels.numel() + 1:
            raise ValueError("Expected one query after all support images")
        embeddings, backbone_embeddings = self.encoder(images, return_backbone=True)
        # The attention embeddings can have virtually identical cosines across
        # images. Use the pretrained backbone representation to build the graph.
        backbone_features = F.normalize(backbone_embeddings, dim=1)
        edges = dense_adjacency(backbone_features)
        adjacency = normalize_adjacency(edges)
        one_hot = F.one_hot(support_labels, num_classes=self.way).to(embeddings.dtype)
        counts = one_hot.sum(dim=0).clamp_min(1)
        membership = torch.cat((one_hot.T, one_hot.new_zeros(self.way, 1)), dim=1)
        known = torch.cat((one_hot.new_ones(images.size(0) - 1), one_hot.new_zeros(1)))
        # Each candidate graph sees shared image features and features gated by
        # membership. This lets class scores depend on the *content* of labeled
        # supports even when all GCN ReLUs stay in the same activation regime.
        # The query has neither a label nor gated support features.
        image_features = torch.cat((backbone_features, F.normalize(embeddings, dim=1)), dim=1)
        shared = image_features.unsqueeze(0).expand(self.way, -1, -1)
        gated = membership.unsqueeze(-1) * shared
        nodes = torch.cat((shared, membership.unsqueeze(-1),
                           known[None, :, None].expand(self.way, -1, -1), gated), dim=-1)
        hidden = F.relu(self.gcn1(adjacency @ nodes))
        hidden = F.relu(self.gcn2(adjacency @ hidden))
        # Average support affinity per class; preserve this direct label path
        # even if the learned embeddings temporarily collapse during training.
        evidence = edges[-1, :-1] @ one_hot / counts
        logits = self.readout(torch.cat((hidden[:, -1], evidence[:, None]), dim=1)).squeeze(-1)
        baseline_scores = (backbone_features[:-1] @ backbone_features[-1]) @ one_hot / counts
        if not diagnostics:
            return logits

        normalized = F.normalize(embeddings, dim=1)
        cosine = normalized @ normalized.T
        off_diagonal = cosine[~torch.eye(cosine.size(0), dtype=torch.bool, device=cosine.device)]
        # The query has no supplied label; measure the class evidence its support edges carry.
        mass = edges[-1, :-1] @ one_hot
        mass = mass / mass.sum().clamp_min(1e-12)
        return logits, {
            "degree": (edges[-1, :-1] > 0).sum().item(),
            "cosine_std": off_diagonal.std(unbiased=False).item(),
            "cosine_range": (off_diagonal.max() - off_diagonal.min()).item(),
            "affinity_std": edges[-1, :-1].std(unbiased=False).item(),
            "label_mass_range": (mass.max() - mass.min()).item(),
            "baseline_prediction": baseline_scores.argmax().item(),
            "evidence_prediction": evidence.argmax().item(),
            "evidence_weight": self.readout.weight[0, -1].item(),
        }


def evaluate(models, datasets, configurations, episodes, seed, transform, device, split_name,
             diagnostics=False):
    for model in models.values():
        model.eval()
    results, details = {}, {}
    with torch.no_grad():
        for dataset_name, splits in datasets.items():
            way, shots = configurations[dataset_name]
            for shot in shots:
                rng = random.Random((seed + (0 if split_name == "val" else 100000)) * 1009 +
                                    DATASETS.index(dataset_name) * 101 + shot)
                correct = baseline_correct = evidence_correct = 0
                counts = [0] * way
                totals = dict(loss=0.0, margin=0.0, degree=0.0, cosine_std=0.0,
                              cosine_range=0.0, affinity_std=0.0, label_mass_range=0.0,
                              evidence_weight=0.0)
                for _ in range(episodes):
                    images, labels, target = make_episode(splits[split_name], way, shot, rng, transform)
                    output = models[way](images.to(device), labels.to(device), diagnostics=diagnostics)
                    logits, info = output if diagnostics else (output, None)
                    prediction = logits.argmax().item()
                    correct += prediction == target
                    if diagnostics:
                        counts[prediction] += 1
                        baseline_correct += info["baseline_prediction"] == target
                        evidence_correct += info["evidence_prediction"] == target
                        totals["loss"] += F.cross_entropy(logits[None],
                                                           torch.tensor([target], device=device)).item()
                        top_two = logits.topk(2).values
                        totals["margin"] += (top_two[0] - top_two[1]).item()
                        for key in ("degree", "cosine_std", "cosine_range", "affinity_std",
                                    "label_mass_range", "evidence_weight"):
                            totals[key] += info[key]
                results[(dataset_name, shot)] = correct / episodes
                if diagnostics:
                    details[(dataset_name, shot)] = {
                        "predictions": counts, "baseline": baseline_correct / episodes,
                        "evidence": evidence_correct / episodes,
                        **{key: value / episodes for key, value in totals.items()},
                    }
    return (results, details) if diagnostics else results


def show_results(name, results, episodes):
    for (dataset_name, shot), accuracy in results.items():
        print(f"  {name}: {dataset_name}, {shot}-shot: {accuracy:.1%} "
              f"({round(accuracy * episodes)}/{episodes})", flush=True)


def show_diagnostics(details):
    for (dataset_name, shot), values in details.items():
        print(f"  diagnostics: {dataset_name}, {shot}-shot | predictions {values['predictions']} "
              f"| backbone cosine baseline {values['baseline']:.1%} "
              f"| raw graph evidence {values['evidence']:.1%} "
              f"(weight {values['evidence_weight']:.2f}) | loss {values['loss']:.3f} "
              f"| logit margin {values['margin']:.3f} | query degree {values['degree']:.1f} "
              f"| attention cosine std/range {values['cosine_std']:.3f}/{values['cosine_range']:.3f} "
              f"| query affinity std {values['affinity_std']:.3f} "
              f"| query label-mass range {values['label_mass_range']:.3f}", flush=True)


def main():
    args = arguments()
    if args.way < 2 or not args.shots or min(args.shots) < 1:
        raise ValueError("--way must be >=2 and --shots must be positive")
    if min(args.epochs, args.episodes_per_epoch, args.eval_episodes) < 1 or args.lr <= 0:
        raise ValueError("Epoch/episode counts and learning rate must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)
    names = DATASETS if args.dataset == "all" else (args.dataset,)
    configurations = {
        name: (2, (1, 5)) if name == DATASETS[0] else (args.way, tuple(args.shots))
        for name in names
    }
    datasets = {
        name: split_images(args.data_root / name, way, max(shots), args.seed)
        for name, (way, shots) in configurations.items()
    }

    # Same ImageNet preprocessing used by rn.py; valid also for --no-pretrained.
    transform = ResNet18_Weights.DEFAULT.transforms()
    models = {
        way: FewShotGCN(way, not args.no_pretrained, args.train_backbone).to(device)
        for way in {way for way, _ in configurations.values()}
    }
    print(f"Device: {device} | dataset root: {args.data_root.resolve()}", flush=True)
    for dataset_name, splits in datasets.items():
        way, shots = configurations[dataset_name]
        model = models[way]
        for shot in sorted(set(shots)):
            # Keep training the same model across stages, starting from the previous
            # stage's best weights; reset optimizer history for each new stage.
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
            stage_datasets = {dataset_name: splits}
            stage_configurations = {dataset_name: (way, (shot,))}
            checkpoint = args.output_dir / dataset_name / f"{shot}-shot-best.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            best = -1.0
            print(f"Training {dataset_name}, {shot}-shot ({args.epochs} epochs, fully connected graph)", flush=True)
            for epoch in range(1, args.epochs + 1):
                model.train()
                total_loss = correct = 0
                for _ in range(args.episodes_per_epoch):
                    images, labels, target = make_episode(splits["train"], way, shot, rng, transform)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(images.to(device), labels.to(device))
                    loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target], device=device))
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                    correct += logits.argmax().item() == target
                evaluation = evaluate(models, stage_datasets, stage_configurations, args.eval_episodes,
                                      args.seed, transform, device, "val", diagnostics=args.diagnostics)
                val, details = evaluation if args.diagnostics else (evaluation, None)
                accuracy = val[(dataset_name, shot)]
                print(f"Epoch {epoch}/{args.epochs} | {dataset_name}, {shot}-shot "
                      f"| train loss {total_loss / args.episodes_per_epoch:.4f} "
                      f"| train acc {correct / args.episodes_per_epoch:.1%} "
                      f"| val acc {accuracy:.1%}", flush=True)
                show_results("val", val, args.eval_episodes)
                if details is not None:
                    show_diagnostics(details)
                if accuracy > best:
                    best = accuracy
                    torch.save({"model_state_dicts": {way: model.state_dict()},
                                "configurations": stage_configurations,
                                "epoch": epoch, "dataset_names": [dataset_name],
                                "pretrained": not args.no_pretrained}, checkpoint)
            # Load only tensors/primitive metadata from our own checkpoint, never from untrusted sources.
            state = torch.load(checkpoint, map_location=device, weights_only=True)["model_state_dicts"][way]
            model.load_state_dict(state)
            test = evaluate(models, stage_datasets, stage_configurations, args.eval_episodes,
                            args.seed, transform, device, "test")
            print(f"Best checkpoint: {checkpoint} (val acc {best:.1%})")
            show_results("test", test, args.eval_episodes)


if __name__ == "__main__":
    main()
