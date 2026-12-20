import argparse
import csv
import logging
import time
import copy
import json
import os
import random
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from source.AGfsl import AGFSL
from source.augmentation import ImageAugmenter
from source.dataloader import DataLoader

LAYERS = ('layer2', 'layer3', 'layer4')


def list_available_datasets(root):
    return sorted(p.name for p in Path(root).iterdir() if p.is_dir())


def exclude_train_from_test(train_ds, test_ds):
    if isinstance(train_ds, str):
        train_ds = [train_ds]
    return [name for name in test_ds if name not in train_ds]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def absolute_image_paths(df, root):
    df = df.copy()
    df['image_path'] = df['image_path'].map(
        lambda p: str((Path(root) / p).resolve()))
    return df


def calculate_episode_accuracy(results, query):
    truth = query['label'].to_numpy()
    return {layer: float(np.mean(np.asarray(results[layer]['predictions']) == truth))
            for layer in LAYERS}


def summarize_accuracies(history):
    summary = {}
    for layer in LAYERS:
        values = np.asarray(history[layer], dtype=float)
        n = len(values)
        std = float(values.std(ddof=1)) if n > 1 else 0.0
        summary[layer] = {'mean': float(values.mean()), 'std': std,
                          'ci95': float(1.96 * std / np.sqrt(n)), 'episodes': n}
    return summary


def print_summary(summary):
    for layer, result in summary.items():
        print(f"{layer}: {result['mean']:.2%} ± {result['ci95']:.2%} (approx. 95% CI)")


def run_episode(agfsl, loader, root, augment=True):
    support, query = loader.generate_episode()
    query = absolute_image_paths(query, root)
    if augment:
        with TemporaryDirectory(prefix='agfsl-augment-') as aug_dir:
            augmented = ImageAugmenter(root=root, out_dir=aug_dir).augment(support)
            results = agfsl(support=augmented, query=query, use_root=False)
    else:
        support = absolute_image_paths(support, root)
        results = agfsl(support=support, query=query, use_root=False)
    return results, calculate_episode_accuracy(results, query)



class EpisodeLogger:
    def __init__(self, directory):
        self.directory = directory
        self.logger = logging.getLogger('agfsl.experiment')
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        for handler in list(self.logger.handlers):
            self.logger.removeHandler(handler)
            handler.close()
        formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
        for handler in (logging.StreamHandler(), logging.FileHandler(directory / 'experiment.log', encoding='utf-8')):
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def record(self, phase, source, target, source_episode, target_episode, results, accuracies, elapsed, targets):
        rows = []
        for layer in LAYERS:
            result = results[layer]
            backbone = result['backbone_history']
            refinement = result['refinement_history']
            best = int(np.argmin(backbone['train_loss']))
            row = dict(timestamp=datetime.now().isoformat(timespec='seconds'), phase=phase,
                       source_dataset=source, target_dataset=target, target_datasets=';'.join(targets),
                       source_episode=source_episode, target_episode=target_episode,
                       layer=layer, query_accuracy=accuracies[layer],
                       query_count=len(result['predictions']),
                       backbone_best_epoch=best+1, backbone_train_loss=backbone['train_loss'][best],
                       backbone_train_accuracy=backbone['train_acc'][best],
                       refinement_train_loss=refinement[-1]['loss'],
                       refinement_train_accuracy=refinement[-1]['accuracy'],
                       episode_seconds=round(elapsed, 3))
            rows.append(row)
            self.logger.info('%s | source=%s | target=%s | source_episode=%s | target_episode=%s | %s | query_acc=%.2f%% | backbone_loss=%.6f | refinement_loss=%.6f | seconds=%.2f',
                             phase, source, target or '-', source_episode, target_episode, layer,
                             100*accuracies[layer], row['backbone_train_loss'], row['refinement_train_loss'], elapsed)
            with open(self.directory / 'episode_details.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({**row, 'backbone_history': backbone, 'refinement_history': refinement}) + '\n')
        path = self.directory / 'episodes.csv'
        header = not path.exists() or path.stat().st_size == 0
        with open(path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            if header:
                writer.writeheader()
            writer.writerows(rows)
        return rows

def evaluate_targets(agfsl, test_loaders, args, episode_i, source, episode_logger):
    source_state = copy.deepcopy(agfsl.state_dict())
    previous_mode = agfsl.training
    previous_grad = {name: p.requires_grad for name, p in agfsl.named_parameters()}
    target_results = {}
    agfsl.eval()
    try:
        for target, loader in test_loaders.items():
            print(f'\nTARGET DATASET: {target} | After source episode {episode_i + 1}')
            history = {layer: [] for layer in LAYERS}
            metrics = []
            for test_i in range(args.test_episodes):
                agfsl.load_state_dict(source_state)
                agfsl.eval()
                print(f'Target episode {test_i + 1}/{args.test_episodes}')
                # Forward still adapts on target support; gradients are required.
                started = time.perf_counter()
                results, accuracies = run_episode(agfsl, loader, args.root,
                                            augment=not args.no_augmentation)
                metrics.extend(episode_logger.record("test", source, target, episode_i+1, test_i+1, results, accuracies, time.perf_counter()-started, list(test_loaders)))
                for layer, accuracy in accuracies.items():
                    history[layer].append(accuracy)
                    print(f'{layer}: {accuracy:.2%}')
            summary = summarize_accuracies(history)
            print(f'\nTarget summary: {target}')
            print_summary(summary)
            target_results[target] = {'history': history, 'summary': summary, 'metrics': metrics}
    finally:
        agfsl.load_state_dict(source_state)
        for name, p in agfsl.named_parameters():
            p.requires_grad_(previous_grad[name])
        agfsl.train(previous_mode)
    return target_results


def save_json(path, data):
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=4)


def main():
    parser = argparse.ArgumentParser(description='Progressive AGFSL cross-dataset episodes')
    parser.add_argument('--root', default='datasets')
    parser.add_argument('--train-dataset', default='all')
    parser.add_argument('--test-dataset', default='all')
    parser.add_argument('-n', '--way', type=int, default=5)
    parser.add_argument('-k', '--shot', type=int, default=5)
    parser.add_argument('-q', '--query', type=int, default=15, dest='query_per_class')
    parser.add_argument('--train-episodes', type=int, default=100)
    parser.add_argument('--test-episodes', type=int, default=20, help='Target episodes after each source episode, per target dataset')
    parser.add_argument('--backbone-epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs-per-layer', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--no-augmentation', action='store_true')
    args = parser.parse_args()
    if args.way < 2 or args.shot < 1 or args.query_per_class < 1:
        parser.error('way must be >= 2; shot and query must be >= 1')
    if min(args.train_episodes, args.test_episodes, args.backbone_epochs,
           args.epochs_per_layer, args.batch_size) < 1:
        parser.error('Episode counts, epoch counts and batch size must be >= 1')
    if args.lr <= 0:
        parser.error('Learning rate must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    if not os.path.isdir(args.root):
        parser.error(f'Dataset root does not exist: {args.root}')
    args.root = str(Path(args.root).resolve())
    set_seed(args.seed)
    available = list_available_datasets(args.root)
    for name in (args.train_dataset, args.test_dataset):
        if name != 'all' and name not in available:
            parser.error(f'Unknown dataset: {name}')
    train_ds = available if args.train_dataset == 'all' else [args.train_dataset]
    test_ds = available if args.test_dataset == 'all' else [args.test_dataset]
    pairs = {source: exclude_train_from_test(source, test_ds) for source in train_ds}
    if not any(pairs.values()):
        parser.error('No distinct source and target datasets found')
    print('\n' + '=' * 70)
    print('EXPERIMENT CONFIGURATION')
    for source, targets in pairs.items():
        print(f"Source: {source} | Targets: {', '.join(targets) or '(none; skipped)'}")
    print('=' * 70, flush=True)
    output_dir = Path(args.output_dir) / datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / 'config.json', vars(args))
    episode_logger = EpisodeLogger(output_dir)
    episode_logger.logger.info('Configuration: %s', vars(args))
    episode_logger.logger.info('Source/target pairs: %s', pairs)
    experiment_results = {}
    for source, targets in pairs.items():
        if not targets:
            continue
        dataset_output = output_dir / source
        dataset_output.mkdir(parents=True, exist_ok=True)
        agfsl = AGFSL(root=args.root, device=args.device, way=args.way,
                      backbone_epochs=args.backbone_epochs, lr=args.lr,
                      epochs_per_layer=args.epochs_per_layer, batch_size=args.batch_size).to(args.device)
        def make_loader(dataset):
            return DataLoader(args.root, dataset, way=args.way, shot=args.shot,
                              query_per_class=args.query_per_class)
        train_loader = make_loader(source)
        test_loaders = {target: make_loader(target) for target in targets}
        train_history = {layer: [] for layer in LAYERS}
        evaluation_history = []
        experiment_results[source] = {'source_dataset': source, 'target_datasets': targets,
                                      'train_history': train_history,
                                      'evaluation_history': evaluation_history}
        for episode_i in range(args.train_episodes):
            print('\n' + '=' * 70)
            print(f'SOURCE: {source} | TARGETS: {targets}')
            print(f'TRAINING EPISODE: {episode_i + 1}/{args.train_episodes}')
            agfsl.train()
            started = time.perf_counter()
            results, accuracies = run_episode(agfsl, train_loader, args.root,
                                        augment=not args.no_augmentation)
            source_metrics = episode_logger.record('train', source, '', episode_i+1, '', results, accuracies, time.perf_counter()-started, targets)
            print('SOURCE ACCURACY')
            for layer, accuracy in accuracies.items():
                train_history[layer].append(accuracy)
                print(f'{layer}: {accuracy:.2%}')
            agfsl.eval()
            target_results = evaluate_targets(agfsl, test_loaders, args, episode_i, source, episode_logger)
            evaluation_history.append({'source_episode': episode_i + 1,
                                       'source_accuracy': accuracies, 'source_metrics': source_metrics,
                                       'target_results': target_results})
            torch.save(agfsl.state_dict(), dataset_output / 'agfsl_latest.pth')
            save_json(output_dir / 'results.json', experiment_results)
        summary = summarize_accuracies(train_history)
        experiment_results[source]['train_summary'] = summary
        print(f'\nFINAL SOURCE SUMMARY: {source}')
        print_summary(summary)
        torch.save(agfsl.state_dict(), dataset_output / 'agfsl_trained.pth')
        save_json(output_dir / 'results.json', experiment_results)
        del agfsl
        if args.device == 'cuda':
            torch.cuda.empty_cache()
    print(f'\nEXPERIMENT COMPLETED\nResults saved to: {output_dir}')


if __name__ == '__main__':
    main()