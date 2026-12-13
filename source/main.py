import argparse
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.feature_extraction import create_feature_extractor

from source.AGfsl import AGFSL
from source.augmentation import ImageAugmenter
from source.dataloader import DataLoader
from source.resnet18 import build_resnet18_layer4_trainable, fine_tune_resnet18, fine_tune_resnet18_on_support

def run_one_episode(model, loader, backbone, optimizer=None, episode=None):
    support, query = episode if episode is not None else loader.generate_episode()
    model.train(optimizer is not None)

    backbone.eval()
    with torch.set_grad_enabled(optimizer is not None):
        support_episode = model(support, backbone)
        query_episode = model(query, backbone)
        logits, classes = model.class_logits(query_episode['feature'], support_episode)
        targets = torch.as_tensor(
            np.searchsorted(classes, query_episode['label']),
            dtype=torch.long,
            device=logits.device,
        )
        loss = F.cross_entropy(logits, targets)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        correct = (logits.argmax(dim=1) == targets).sum().item()
    return loss.item(), correct, len(query)

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate cross-dataset few-shot episodes")
    parser.add_argument('--root', default='datasets')
    parser.add_argument('--train-dataset', default='skin-cancer9-classesisic')
    parser.add_argument('--test-dataset', default='crop-disease-detection-dataset')
    parser.add_argument('-n', '--way', type=int, default=5)
    parser.add_argument('-k', '--shot', type=int, default=5)
    parser.add_argument('-q', '--query', type=int, default=15, dest='query_per_class')
    parser.add_argument('--train-episodes', type=int, default=100)
    parser.add_argument('--test-episodes', type=int, default=20)
    parser.add_argument('--backbone-epochs', type=int, default=5,
                        help='ResNet-18 epochs for initial training and each test support episode; 0 skips both')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu', 'cuda'],
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.way < 2 or args.shot < 1 or args.query_per_class < 1:
        parser.error('way must be >= 2; shot and query must be >= 1')
    if args.train_episodes < 1 or args.test_episodes < 1 or args.backbone_epochs < 0:
        parser.error('train/test episodes must be >= 1 and backbone epochs >= 0')
    if args.train_dataset == args.test_dataset:
        parser.error('train and test datasets must differ')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_loader = DataLoader(args.root, args.train_dataset, args.way, args.shot, args.query_per_class)
    test_loader = DataLoader(args.root, args.test_dataset, args.way, args.shot, args.query_per_class)
    # Fail early on a missing manifest or on too few classes.
    for loader in (train_loader, test_loader):
        if loader.load().label.nunique() < args.way:
            parser.error(f'{loader.dataset_name} has fewer than {args.way} classes')

    if args.backbone_epochs:
        # Use a larger, separate sample for the backbone if the episodic shot is small.
        backbone_loader = DataLoader(args.root, args.train_dataset, args.way, max(args.shot, 5), args.query_per_class)
        backbone_support, _ = backbone_loader.generate_episode()
        with TemporaryDirectory(prefix='agfsl-augment-') as aug_dir:
            augmented = ImageAugmenter(root=args.root, out_dir=aug_dir).augment(backbone_support)
            resnet, _ = fine_tune_resnet18(
                augmented, num_classes=args.way, epochs=args.backbone_epochs,
                batch_size=4, device=args.device,
            )
    else:
        resnet = build_resnet18_layer4_trainable(num_classes=args.way).to(args.device)

    backbone = create_feature_extractor(
        resnet,
        return_nodes={'layer2': 'layer2', 'layer3': 'layer3', 'layer4': 'layer4'},
    ).to(args.device).eval()
    backbone.requires_grad_(False)

    model = AGFSL(root=args.root, device=args.device).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for episode in range(1, args.train_episodes + 1):
        loss, correct, total = run_one_episode(model, train_loader, backbone, optimizer)
        print(f'train {episode}/{args.train_episodes}: loss={loss:.4f} accuracy={correct}/{total} ({correct/total}%)', flush=True)

    total_correct, total_queries = 0, 0
    for episode in range(1, args.test_episodes + 1):
        support, query = test_loader.generate_episode()
        if args.backbone_epochs:
            adapted_resnet = fine_tune_resnet18_on_support(
                resnet, support, root=args.root, epochs=args.backbone_epochs,
                batch_size=4, lr=args.lr, device=args.device,
            )
            test_backbone = create_feature_extractor(
                adapted_resnet,
                return_nodes={'layer2': 'layer2', 'layer3': 'layer3', 'layer4': 'layer4'},
            ).to(args.device).eval()
            test_backbone.requires_grad_(False)
        else:
            test_backbone = backbone
        loss, correct, total = run_one_episode(
            model, test_loader, test_backbone, episode=(support, query),
        )
        total_correct += correct
        total_queries += total
        print(f'test {episode}/{args.test_episodes}: loss={loss:.4f} accuracy={correct}/{total} ({correct/total}%)', flush=True)
    print(f'{args.test_dataset}: {total_correct}/{total_queries} = '
          f'{total_correct / total_queries:.2%} query accuracy')


if __name__ == '__main__':
    main()
