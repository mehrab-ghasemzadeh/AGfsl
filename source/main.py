import os
import argparse
from source.dataloader import DataLoader
from source.augmentation import ImageAugmenter
# from source.resnet18 import fine_tune_resnet18
import torch
import torch.nn as nn
from torchvision import transforms
import torch.nn.functional as F
from torchvision.models.feature_extraction import create_feature_extractor
from PIL import Image
from pathlib import Path
# from source.AGfsl import refine_features
from source.AGfsl import AGFSL

ckpt_path = 'best_resnet18.pt'

# def run_one_episode(agfsl, support_df, query_df, resnet18):
#     support_episode = agfsl.forward(support_df, resnet18)
#     print("support_episode.shape : ",support_episode['feature'].shape)
#     predict_query = agfsl.predict(query_dataset=query_df, support_episode=support_episode, resnet18fe=resnet18)
#     t = 0
#     f = 0
#     for i, j in zip(predict_query['label_predicted'], predict_query['label_true']):
#         if i==j:
#             t += 1
#         else:
#             f += 1
#     print(f'T : {t} ({t/(t+f)}%), F : {f} ({f/(t+f)}%)')

# def calculate_adjacency(x, sigma=0.5):
#     if sigma <= 0:
#         raise ValueError("sigma must be positive")
#     if isinstance(x, list):
#         x = torch.cat(x, dim=0)
#     x = x.flatten(start_dim=1)
#     x_norm = F.normalize(x, p=2, dim=1)
#     cosine_adj = x_norm @ x_norm.T
#     distances = torch.cdist(x, x, p=2).pow(2)
#     gaussian_adj = torch.exp(-distances / (2 * sigma ** 2))
#     return cosine_adj, gaussian_adj

def main():
    parser = argparse.ArgumentParser(description="Few-shot episode generator")
    parser.add_argument('--root', type=str, default='datasets')
    parser.add_argument("-n", "--way", type=int, default=5, help="classes per episode")
    parser.add_argument("-k", "--shot", type=int, default=5)
    parser.add_argument("-q", "--query", type=int, default=15, dest="query_per_class")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    agfsl = AGFSL(root=args.root, device=args.device).to(args.device)
    # print(agfsl)
    # return

    for c in os.listdir('datasets'):
        if c.find('.csv') == -1:
            # DL = DataLoader(root=args.root, dataset_name=c, way=args.way, shot=args.shot, query_per_class=args.query_per_class)
            # support, query = DL.generate_episode()
            # aug = ImageAugmenter(root=args.root, out_dir="support_temp", size=224)
            # support_aug = aug.augment(support)
            # model_resnet18, le = fine_tune_resnet18(support_aug, epochs=5)
            # ckpt = torch.load(ckpt_path, map_location="cpu")
            # model_resnet18.load_state_dict(ckpt["model"])
            # classes = ckpt["classes"]
            # run_one_episode(agfsl, support_aug, query, model_resnet18)
            # agfsl.train(support_aug, query)
            agfsl.train(root=args.root, way=args.way, shot=args.shot, query_per_class=args.query_per_class)
            return
    return

if __name__ == "__main__":
    main()













