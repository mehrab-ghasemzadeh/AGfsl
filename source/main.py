import argparse
import os
import random
from pathlib import Path
from datetime import datetime
from tempfile import TemporaryDirectory
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.feature_extraction import create_feature_extractor

from source.AGfsl import AGFSL
from source.augmentation import ImageAugmenter
from source.dataloader import DataLoader
from source.resnet18 import build_resnet18_layer4_trainable, fine_tune_resnet18, fine_tune_resnet18_on_support


def list_available_datasets(root):
    ls = os.listdir(root)
    return [_ for _ in ls if _.find('.csv') == -1]

def exclude_train_from_test(train_ds, test_ds):
    filtered = [x for x in test_ds if x not in train_ds]
    return filtered



def main():
    parser = argparse.ArgumentParser(description="Train and evaluate cross-dataset few-shot episodes")
    parser.add_argument('--root', default='datasets')
    parser.add_argument('--train-dataset', default='all')
    parser.add_argument('--test-dataset', default='all')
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
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



    train_ds, test_ds = [], []
    train_ds = list_available_datasets(args.root) if args.train_dataset == 'all' else list_available_datasets(args.root) + [args.train_dataset]
    for train_dataset in train_ds:
        agfsl = AGFSL(root=args.root ,device=args.device, way=args.way, backbone_epochs=args.backbone_epochs, lr=args.lr)
        test_ds = list_available_datasets(args.root) if args.test_dataset == 'all' else list_available_datasets(args.root) + [args.test_dataset]
        test_ds = exclude_train_from_test(train_dataset, test_ds)
        loader = DataLoader(args.root, train_dataset, way=args.way, shot=args.shot, query_per_class=args.query_per_class)
        for episode_i in range(args.train_episodes):
            support, query = loader.generate_episode()


            with TemporaryDirectory(prefix='agfsl-augment-') as aug_dir:
                augmented = ImageAugmenter(root=args.root, out_dir=aug_dir).augment(support)
                resnet = build_resnet18_layer4_trainable(num_classes=args.way).to(args.device)
                # resnet, _ = fine_tune_resnet18(df=augmented, root=None, num_classes=args.way, epochs=args.backbone_epochs, lr=args.lr, device=args.device, verbose=True)
                # resnet = fine_tune_resnet18_on_support(resnet, augmented, root=None, epochs=5, batch_size=4, lr=1e-4, device=args.device)
                agfsl(augmented, query, use_root=False, backbone=resnet, ckpt_path="r18s.pt")
            # print(support.info(), query.info())



            return




# adapted_resnet = fine_tune_resnet18_on_support(resnet, support, root=args.root, epochs=args.backbone_epochs, batch_size=4, lr=args.lr, device=args.device)
if __name__ == "__main__":
    main()