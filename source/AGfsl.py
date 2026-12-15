import torch
import torch.nn as nn
import torch.nn.functional as F
from source.resnet18 import extract_features
from PIL import Image
import math
import numpy as np
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.feature_extraction import create_feature_extractor
import os

def open_image(src, root=None):
    if not root == None:
        return Image.open(os.path.join(root, src)).convert("RGB")
    return Image.open(src).convert("RGB")


# class AdaptiveGatedFusion(nn.Module):
#     def __init__(self, channels=512):
#         super().__init__()
#         self.gate = nn.Sequential(
#             nn.Linear(channels * 3, channels),
#             nn.ReLU(),
#             nn.Linear(channels, 3)
#         )
#     def forward(self, r1, r2, r3):
#         g = torch.cat([r1, r2, r3], dim=1)
#         weights = torch.softmax(self.gate(g), dim=1)
#         w1 = weights[:, 0:1]
#         w2 = weights[:, 1:2]
#         w3 = weights[:, 2:3]
#         r_fused = w1 * r1 + w2 * r2 + w3 * r3
#         return r_fused

class AdaptiveGatingFusion(nn.Module):
    def __init__(self, channels=512, num_inputs=3):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(channels * num_inputs, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, num_inputs)
        )
    def forward(self, x1, x2, x3):
        x = torch.cat([x1, x2, x3], dim=-1)
        scores = self.gate(x)
        weights = F.softmax(scores, dim=-1)
        fused = (
            weights[..., 0:1] * x1 +
            weights[..., 1:2] * x2 +
            weights[..., 2:3] * x3
        )
        return fused, weights

class Attention(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.dim = dim
        self.lq = nn.Linear(dim, dim, bias=True)
        self.lk = nn.Linear(dim, dim, bias=True)
        self.lv = nn.Linear(dim, dim, bias=True)
    def forward(self, x, skip=True):
        q = self.lq(x).unsqueeze(-1)
        k = self.lk(x).unsqueeze(-1)
        v = self.lv(x).unsqueeze(-1)
        # print('q',q.shape)
        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.dim)
        # print('scores',scores.shape)
        attention = scores.softmax(dim=-1)
        out = (attention @ v).squeeze(-1)
        if skip:
            return x + out
        return out

class AGFSL(nn.Module):
    def __init__(self, root, device):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.l2 = nn.Linear(128, 512, bias=True)
        self.l3 = nn.Linear(256, 512, bias=True)
        self.l4 = nn.Linear(512, 512, bias=True)
        # self.AGF = AdaptiveGatedFusion(channels=512)
        self.AGF = AdaptiveGatingFusion()
        self.ATT = Attention(dim=512)
        self.pool = nn.AdaptiveAvgPool2d((7, 7))
        self.CAM_l1 = nn.Linear(512, 384)
        self.CAM_l2 = nn.Linear(384, 512)
        self.root = root
        self.device = device

    def CAM(self, tensor):
        tensor = tensor.permute(0, 3, 1, 2)
        avg_pool = nn.AdaptiveAvgPool2d(1)
        max_pool = nn.AdaptiveMaxPool2d(1)
        avg_vec = avg_pool(tensor).flatten(1)  
        max_vec = max_pool(tensor).flatten(1)
        avg_vec = self.CAM_l1(avg_vec)
        avg_vec = self.CAM_l2(avg_vec)
        max_vec = self.CAM_l1(max_vec)
        max_vec = self.CAM_l2(max_vec)
        return torch.sigmoid(max_vec + avg_vec)

    def apply_channel_weights(self, features, weights):
        weights = weights.unsqueeze(1).unsqueeze(1)
        return features * weights

    def feature_adaptation_module(self, tensor):
        tensor_CAM = self.CAM(tensor)
        return self.apply_channel_weights(tensor, tensor_CAM)

    def refine_features(self, image, resnet18fe):
        RL2, RL3, RL4 = extract_features(
            model=resnet18fe,
            image=image
        )
        device = self.l2.weight.device
        RL2 = RL2.to(device)
        RL3 = RL3.to(device)
        RL4 = RL4.to(device)

        RL2 = self.pool(RL2)
        RL3 = self.pool(RL3)
        RL4 = self.pool(RL4)
        RL2 = RL2.permute(0, 2, 3, 1)
        RL3 = RL3.permute(0, 2, 3, 1)
        RL4 = RL4.permute(0, 2, 3, 1)
        RL2 = self.l2(RL2)
        RL3 = self.l3(RL3)
        RL4 = self.l4(RL4)
        RF, fusion_weights = self.AGF(RL2, RL3, RL4)
        RFAM = self.feature_adaptation_module(RF)
        RCAM = self.CAM(RFAM)
        RA = self.ATT(RCAM)
        return RA

    def forward(self, dataset, resnet18fe):
        features = []
        labels = []
        for row in dataset.itertuples(index=False):
            features.append(self.refine_features(
                image=open_image(row.image_path, self.root),
                resnet18fe=resnet18fe,
            ))
            labels.append(row.label)
        return {
            'feature': torch.cat(features, dim=0),
            'label': np.asarray(labels),
        }

    # def class_logits(self, query_features, support_episode, temperature=0.1):
    #     """Differentiable, class-balanced cosine scores for an episode."""
    #     if temperature <= 0:
    #         raise ValueError("temperature must be positive")
    #     support = support_episode['feature']
    #     labels = np.asarray(support_episode['label'])
    #     print(query_features.shape)
    #     query_features = query_features.mean(dim=(1, 2))
    #     support = support.mean(dim=(1, 2))
    #     classes, class_ids = np.unique(labels, return_inverse=True)
    #     query_features = F.normalize(query_features, dim=-1)
    #     support = F.normalize(support, dim=-1)
    #     similarities = (query_features @ support.T) / temperature
    #     logits = torch.stack([
    #         torch.logsumexp(similarities[:, class_ids == index], dim=1) - math.log(int((class_ids == index).sum()))
    #         for index in range(len(classes))
    #     ], dim=1)
    #     return logits, classes
    def class_logits(self, query_features, support_episode, temperature=0.1):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        support = support_episode['feature']
        labels = np.asarray(support_episode['label'])
        if query_features.ndim == 4:
            query_features = query_features.mean(dim=(1, 2))
        if support.ndim == 4:
            support = support.mean(dim=(1, 2))
        classes, class_ids = np.unique(labels, return_inverse=True)
        query_features = F.normalize(query_features, dim=-1)
        support = F.normalize(support, dim=-1)
        similarities = (query_features @ support.T) / temperature
        logits = torch.stack([
            torch.logsumexp(similarities[:, class_ids == index], dim=1)
            - math.log(int((class_ids == index).sum()))
            for index in range(len(classes))
        ], dim=1)
        return logits, classes

    def calculate_query_adjacency_gausian(self, query, support_episode, sigma=0.5, k=5):
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if k <= 0:
            raise ValueError("k must be positive")
        x = torch.as_tensor(
            support_episode['feature'],
            dtype=torch.float32,
            device=self.device
        )
        labels = np.asarray(support_episode['label'])
        if not isinstance(query, torch.Tensor):
            query = torch.as_tensor(
                query,
                dtype=torch.float32,
                device=self.device
            )
        query = query.to(device=self.device, dtype=torch.float32)
        query = query.reshape(1, -1)
        x = x.reshape(x.shape[0], -1)
        if query.shape[1] != x.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: "
                f"query={query.shape[1]}, support={x.shape[1]}"
            )
        if len(labels) != x.shape[0]:
            raise ValueError("Number of support labels must match support features")
        distances = torch.cdist(query, x, p=2).pow(2)
        gaussian_adj = torch.exp(
            -distances / (2 * sigma ** 2)
        )
        k = min(k, gaussian_adj.size(1))
        topk_values, topk_indices = torch.topk(
            gaussian_adj,
            k=k,
            dim=1
        )
        topk_weights = F.softmax(topk_values, dim=1)
        topk_labels = labels[topk_indices.squeeze(0).cpu().numpy()]
        return {
            'similarity': topk_weights.detach().cpu().numpy().flatten(),
            'labels': topk_labels,
            'indices': topk_indices.detach().cpu().numpy().flatten()
        }

    def calculate_query_adjacency_cosine(self, query, support_episode, k=5):
        if k <= 0:
            raise ValueError("k must be positive")
        x = torch.as_tensor(
            support_episode['feature'],
            dtype=torch.float32,
            device=self.device
        )
        labels = np.asarray(support_episode['label'])
        if not isinstance(query, torch.Tensor):
            query = torch.as_tensor(
                query,
                dtype=torch.float32,
                device=self.device
            )
        query = query.to(device=self.device, dtype=torch.float32)
        query = query.reshape(1, -1)
        x = x.reshape(x.shape[0], -1)
        if query.shape[1] != x.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: "
                f"query={query.shape[1]}, support={x.shape[1]}"
            )
        if len(labels) != x.shape[0]:
            raise ValueError(
                "Number of support labels must match support features"
            )
        similarities = F.cosine_similarity(
            query,
            x,
            dim=1
        ).unsqueeze(0)
        k = min(k, similarities.size(1))
        topk_values, topk_indices = torch.topk(
            similarities,
            k=k,
            dim=1
        )
        topk_weights = F.softmax(topk_values, dim=1)
        indices = topk_indices.squeeze(0).cpu().numpy()
        topk_labels = labels[indices]
        return {
            'similarity': topk_weights.detach().cpu().numpy().flatten(),
            'cosine_similarity': topk_values.detach().cpu().numpy().flatten(),
            'labels': topk_labels,
            'indices': indices
        }

    def predict_label(self, adj):
        prl = {}
        for score, label in zip(adj['similarity'], adj['labels']):
            if label not in prl:
                prl[label] = score
            else:
                prl[label] += score
        highest = max(prl.values())
        key, highest = max(prl.items(), key=lambda kv: kv[1])
        return key, highest


    def predict(self, query_dataset, support_episode, resnet18fe):
        with torch.no_grad():
            query = self(query_dataset, resnet18fe)
            logits, classes = self.class_logits(query['feature'], support_episode)
            predictions = classes[logits.argmax(dim=1).cpu().numpy()]
        return {
            'label_true': query['label'],
            'label_predicted': predictions,
        }
