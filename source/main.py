import argparse
import os
import random
from pathlib import Path
from datetime import datetime
from tempfile import TemporaryDirectory
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.feature_extraction import create_feature_extractor
from source.AGfsl import AGFSL
from source.augmentation import ImageAugmenter
from source.dataloader import DataLoader
from source.resnet18 import build_resnet18_layer4_trainable, fine_tune_resnet18, fine_tune_resnet18_on_support

def write_log(log_file, message):
    print(message, flush=True)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(message + '\n')

def run_one_episode(model, loader, backbone, optimizer=None, episode=None):
    support, query = episode if episode is not None else loader.generate_episode()
    model.train(optimizer is not None)
    backbone.eval()
    with torch.set_grad_enabled(optimizer is not None):
        support_episode = model(support, backbone)
        query_episode = model(query, backbone)
        logits, classes = model.class_logits(query_episode['feature'], support_episode)
        targets = torch.as_tensor(np.searchsorted(classes, query_episode['label']), dtype=torch.long, device=logits.device)
        ce_loss = F.cross_entropy(logits, targets)
        support_features = support_episode['feature']
        support_labels = np.asarray(support_episode['label'])
        prototypes = []
        for cls in np.unique(support_labels):
            cls_mask = support_labels == cls
            prototypes.append(support_features[cls_mask].mean(dim=0))
        prototypes = torch.stack(prototypes)
        query_features = query_episode['feature'].mean(dim=(1, 2)) if query_episode['feature'].ndim == 4 else query_episode['feature']
        query_features = F.normalize(query_features, dim=-1)
        prototypes = F.normalize(prototypes, dim=-1)
        targets_proto = torch.as_tensor(np.searchsorted(classes, query_episode['label']), dtype=torch.long, device=prototypes.device)
        mse_loss = F.mse_loss(query_features, prototypes[targets_proto])
        loss = ce_loss + mse_loss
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
    parser.add_argument('--test-dataset', default='crop-disease-detection-dataset', help="Target dataset name or 'all' to evaluate all available datasets")
    parser.add_argument('-n', '--way', type=int, default=5)
    parser.add_argument('-k', '--shot', type=int, default=5)
    parser.add_argument('-q', '--query', type=int, default=15, dest='query_per_class')
    parser.add_argument('--train-episodes', type=int, default=100)
    parser.add_argument('--test-episodes', type=int, default=20)
    parser.add_argument('--backbone-epochs', type=int, default=5, help='ResNet-18 epochs for initial training and each test support episode; 0 skips both')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.way < 2 or args.shot < 1 or args.query_per_class < 1:
        parser.error('way must be >= 2; shot and query must be >= 1')
    if args.train_episodes < 1 or args.test_episodes < 1 or args.backbone_epochs < 0:
        parser.error('train/test episodes must be >= 1 and backbone epochs >= 0')
    if args.test_dataset != 'all' and args.train_dataset == args.test_dataset:
        parser.error('train and test datasets must differ')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    if not os.path.isdir(args.root):
        parser.error(f'Dataset root does not exist: {args.root}')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    train_loader = DataLoader(args.root, args.train_dataset, args.way, args.shot, args.query_per_class)
    if args.test_dataset == 'all':
        test_datasets = sorted(name for name in os.listdir(args.root) if os.path.isdir(os.path.join(args.root, name)) and name != args.train_dataset)
    else:
        test_datasets = [args.test_dataset]
    if not test_datasets:
        parser.error('No target datasets found')
    for dataset_name in [args.train_dataset] + test_datasets:
        loader = DataLoader(args.root, dataset_name, args.way, args.shot, args.query_per_class)
        if loader.load().label.nunique() < args.way:
            parser.error(f'{dataset_name} has fewer than {args.way} classes')
    os.makedirs('logs', exist_ok=True)
    log_files = {}
    for dataset_name in test_datasets:
        log_file = os.path.join('logs', f'run{args.train_dataset}_to_{dataset_name}.log')
        log_files[dataset_name] = log_file
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(f'Experiment started: {datetime.now()}\n')
            f.write(f'Training dataset: {args.train_dataset}\n')
            f.write(f'Testing dataset: {dataset_name}\n')
            f.write(f'Way: {args.way}\n')
            f.write(f'Shot: {args.shot}\n')
            f.write(f'Query per class: {args.query_per_class}\n')
            f.write(f'Train episodes: {args.train_episodes}\n')
            f.write(f'Test episodes: {args.test_episodes}\n')
            f.write(f'Backbone epochs: {args.backbone_epochs}\n')
            f.write(f'Learning rate: {args.lr}\n')
            f.write(f'Seed: {args.seed}\n')
            f.write(f'Device: {args.device}\n')
            f.write('=' * 60 + '\n\n')
    if args.backbone_epochs:
        backbone_loader = DataLoader(args.root, args.train_dataset, args.way, max(args.shot, 5), args.query_per_class)
        backbone_support, _ = backbone_loader.generate_episode()
        with TemporaryDirectory(prefix='agfsl-augment-') as aug_dir:
            augmented = ImageAugmenter(root=args.root, out_dir=aug_dir).augment(backbone_support)
            resnet, _ = fine_tune_resnet18(augmented, num_classes=args.way, epochs=args.backbone_epochs, batch_size=4, device=args.device)
    else:
        resnet = build_resnet18_layer4_trainable(num_classes=args.way).to(args.device)
    backbone = create_feature_extractor(resnet, return_nodes={'layer2': 'layer2', 'layer3': 'layer3', 'layer4': 'layer4'}).to(args.device).eval()
    backbone.requires_grad_(False)
    model = AGFSL(root=args.root, device=args.device).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for episode in range(1, args.train_episodes + 1):
        loss, correct, total = run_one_episode(model, train_loader, backbone, optimizer)
        message = f'train {episode}/{args.train_episodes}: loss={loss:.4f} accuracy={correct}/{total} ({correct/total:.2%})'
        print(message, flush=True)
        for log_file in log_files.values():
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(message + '\n')
    results = {}
    for dataset_name in test_datasets:
        write_log(log_files[dataset_name], '\n' + '=' * 60)
        write_log(log_files[dataset_name], f'Evaluating on: {dataset_name}')
        write_log(log_files[dataset_name], '=' * 60)
        test_loader = DataLoader(args.root, dataset_name, args.way, args.shot, args.query_per_class)
        total_correct = 0
        total_queries = 0
        for episode in range(1, args.test_episodes + 1):
            support, query = test_loader.generate_episode()
            if args.backbone_epochs:
                adapted_resnet = fine_tune_resnet18_on_support(resnet, support, root=args.root, epochs=args.backbone_epochs, batch_size=4, lr=args.lr, device=args.device)
                test_backbone = create_feature_extractor(adapted_resnet, return_nodes={'layer2': 'layer2', 'layer3': 'layer3', 'layer4': 'layer4'}).to(args.device).eval()
                test_backbone.requires_grad_(False)
            else:
                test_backbone = backbone
            loss, correct, total = run_one_episode(model, test_loader, test_backbone, episode=(support, query))
            total_correct += correct
            total_queries += total
            message = f'test {episode}/{args.test_episodes}: loss={loss:.4f} accuracy={correct}/{total} ({correct/total:.2%})'
            write_log(log_files[dataset_name], message)
        accuracy = total_correct / total_queries
        results[dataset_name] = {'correct': total_correct, 'total': total_queries, 'accuracy': accuracy}
        write_log(log_files[dataset_name], f'\n{dataset_name}: {total_correct}/{total_queries} = {accuracy:.2%} query accuracy')
    for dataset_name, result in results.items():
        print(f'{dataset_name:<40} {result["correct"]}/{result["total"]} ({result["accuracy"]:.2%})', flush=True)

if __name__ == '__main__':
    main()