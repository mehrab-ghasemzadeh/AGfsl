import os
import math
import tempfile
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models import ResNet18_Weights
from torchvision.models.feature_extraction import create_feature_extractor
from source.progressive_resnet import ProgressiveResNet18
from source.loss import PrototypeContrastiveLoss


def open_image(src, root=None):
    with Image.open(os.path.join(root, src) if root is not None else src) as img:
        return img.convert('RGB')


class EpisodeDataset(Dataset):
    def __init__(self, df, root, class_to_idx, transform):
        self.df = df.reset_index(drop=True)
        self.root, self.class_to_idx, self.transform = root, class_to_idx, transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return self.transform(open_image(row['image_path'], self.root)), self.class_to_idx[row['label']]


class ConvTo512(nn.Module):
    def __init__(self, in_channels, kernel_size=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 512, kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        return self.conv(x)


class cam(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.CAM_l1 = nn.Linear(512, 384)
        self.CAM_l2 = nn.Linear(384, 512)

    def forward(self, tensor):
        tensor = tensor.permute(0, 3, 1, 2)
        avg_vec = nn.AdaptiveAvgPool2d(1)(tensor).flatten(1)
        max_vec = nn.AdaptiveMaxPool2d(1)(tensor).flatten(1)
        avg_vec = self.CAM_l2(self.CAM_l1(avg_vec))
        max_vec = self.CAM_l2(self.CAM_l1(max_vec))
        return torch.sigmoid(max_vec + avg_vec)


class feature_adaptation_module(nn.Module):
    def __init__(self, device, init_dim=512, hidden_dim=256):
        super().__init__()
        self.device = device
        self.cam = cam().to(device)
        self.l1 = nn.Linear(init_dim, hidden_dim, bias=True)
        self.l2 = nn.Linear(hidden_dim, init_dim, bias=True)

    def forward(self, x):
        z = self.l2(self.l1(self.cam(x)))
        return x * z.unsqueeze(1).unsqueeze(1)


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
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dim)
        out = (scores.softmax(dim=-1) @ v).squeeze(-1)
        return x + out if skip else out


class AdaptiveGatedFusion(nn.Module):
    def __init__(self, channels=512):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(channels * 3, channels), nn.ReLU(), nn.Linear(channels, 3))

    def forward(self, r1, r2, r3):
        weights = torch.softmax(self.gate(torch.cat([r1, r2, r3], dim=1)), dim=1)
        return weights[:, 0:1] * r1 + weights[:, 1:2] * r2 + weights[:, 2:3] * r3


class AGFSL(nn.Module):
    def __init__(self, root='', device='cpu', way=5, backbone_epochs=5, lr=1e-4, epochs_per_layer=3, batch_size=8):
        super().__init__()
        self.root, self.device, self.way = root, torch.device(device), way
        self.backbone_epochs, self.lr = backbone_epochs, lr
        self.epochs_per_layer, self.batch_size = epochs_per_layer, batch_size
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.pool = nn.AdaptiveAvgPool2d((7, 7))
        self.conv22, self.conv23, self.conv24 = ConvTo512(128), ConvTo512(256), ConvTo512(512)
        self.fam2 = feature_adaptation_module(self.device)
        self.fam3 = feature_adaptation_module(self.device)
        self.fam4 = feature_adaptation_module(self.device)
        self.cam2, self.cam3, self.cam4 = cam(), cam(), cam()
        self.AGF, self.ATT = AdaptiveGatedFusion(), Attention()
        self.transform = ResNet18_Weights.DEFAULT.transforms()
        self.to(self.device)

    def _layer_modules(self, layer):
        if layer == 0:
            return self.conv22, self.fam2, self.cam2
        if layer == 1:
            return self.conv23, self.fam3, self.cam3
        if layer == 2:
            return self.conv24, self.fam4, self.cam4
        raise ValueError('Expected layer index 0, 1 or 2.')

    def _refine_tensor(self, R, layer):
        conv2, fam, cam_mod = self._layer_modules(layer)
        R = conv2(self.pool(R))
        R = fam(R.permute(0, 2, 3, 1))
        R = cam_mod(R)
        return self.ATT(R) if layer == 2 else R

    def refine_features(self, row, use_root, backbone, layer=2):
        extractor = create_feature_extractor(backbone, return_nodes={f'layer{layer + 2}': 'R'}).eval()
        x = self.transform(open_image(row['image_path'], self.root if use_root else None)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            R = extractor(x)['R']
        return self._refine_tensor(R, layer)

    @torch.no_grad()
    def _extract_maps(self, df, extractor, root):
        maps = []
        for start in range(0, len(df), self.batch_size):
            rows = df.iloc[start:start + self.batch_size]
            x = torch.stack([self.transform(open_image(p, root)) for p in rows['image_path']]).to(self.device)
            maps.append(self.pool(extractor(x)['R']))
        return torch.cat(maps, dim=0)

    def _train_refinement(self, maps, labels, layer, criterion):
        self.eval()
        self.requires_grad_(False)
        modules = list(self._layer_modules(layer))
        if layer == 2:
            modules.append(self.ATT)
        for module in modules:
            module.train()
            module.requires_grad_(True)
        optimizer = torch.optim.AdamW([p for m in modules for p in m.parameters()], lr=self.lr)
        history = []
        for epoch in range(self.epochs_per_layer):
            losses, correct = [], 0
            for i in torch.randperm(len(labels)).tolist():
                optimizer.zero_grad(set_to_none=True)
                # Recompute detached prototypes after each parameter update.
                with torch.no_grad():
                    embeddings = self._refine_tensor(maps, layer)
                    keep = torch.ones(len(labels), dtype=torch.bool, device=labels.device)
                    if (labels == labels[i]).sum().item() > 1:
                        keep[i] = False
                    prototypes = torch.stack([embeddings[keep & (labels == c)].mean(0) for c in range(self.way)])
                R = self._refine_tensor(maps[i:i+1], layer)
                loss = criterion(R, prototypes, labels[i:i+1])
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    sims = F.cosine_similarity(R.detach(), prototypes, dim=-1)
                    probs = sims.softmax(dim=0)
                    pred = probs.argmax().item()
                losses.append(loss.item())
                correct += int(pred == labels[i].item())
                print(f'Layer {layer+2} | Epoch {epoch+1} | Sample {i} | True {labels[i].item()} | Pred {pred} | Loss {loss.item():.4f}')
            history.append({"loss": sum(losses) / len(losses), "accuracy": correct / len(losses)})
        self.eval()
        self.requires_grad_(False)
        return history

    @torch.no_grad()
    def _predict_layer(self, support_maps, query_maps, labels, classes, layer):
        self.eval()
        support_embeddings = self._refine_tensor(support_maps, layer)
        prototypes = torch.stack([support_embeddings[labels == c].mean(0) for c in range(len(classes))])
        query_embeddings = self._refine_tensor(query_maps, layer)
        similarities = F.normalize(query_embeddings, dim=-1) @ F.normalize(prototypes, dim=-1).T
        probabilities = similarities.softmax(dim=1)
        indices = similarities.argmax(dim=1).cpu().tolist()
        return {'predictions': [classes[i] for i in indices], 'probabilities': probabilities.cpu().tolist(), 'similarities': similarities.cpu().tolist(), 'classes': list(classes)}

    def forward(self, support, query, use_root=True, backbone=None, ckpt_path=None):
        if backbone is not None:
            raise ValueError('Each episode must start with a fresh progressive backbone.')
        if torch.is_inference_mode_enabled():
            raise RuntimeError('Episode adaptation requires gradients; do not use inference_mode around forward.')
        if len(support) == 0 or len(query) == 0:
            raise ValueError('Support and query must be nonempty.')
        classes = list(dict.fromkeys(support['label'].tolist()))
        if len(classes) != self.way:
            raise ValueError(f'Expected {self.way} support classes, got {len(classes)}.')
        if self.backbone_epochs < 1 or self.epochs_per_layer < 1:
            raise ValueError('Epoch counts must be positive.')
        class_to_idx = {c: i for i, c in enumerate(classes)}
        root = self.root if use_root else None
        dataset = EpisodeDataset(support, root, class_to_idx, self.transform)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)
        labels = torch.tensor([class_to_idx[c] for c in support['label']], device=self.device)
        criterion = PrototypeContrastiveLoss(alpha=1.0, beta=1.0, margin=0.3)
        results = {}
        # A separate checkpoint directory prevents cross-episode backbone leakage.
        if ckpt_path is not None:
            Path(ckpt_path).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() if ckpt_path is None else tempfile.TemporaryDirectory(dir=ckpt_path) as directory:
            with torch.enable_grad():
                progressive = ProgressiveResNet18(num_classes=self.way, checkpoint_dir=directory, device=self.device, train_full_layer=False)
                for layer in range(3):
                    stage = layer + 2
                    backbone_history = progressive.train_layer(stage, loader, epochs=self.backbone_epochs, lr=self.lr)
                    progressive.load_for_eval(stage)
                    extractor = create_feature_extractor(progressive.model, return_nodes={f'layer{stage}': 'R'}).eval()
                    support_maps = self._extract_maps(support, extractor, root)
                    refinement_history = self._train_refinement(support_maps, labels, layer, criterion)
                    query_maps = self._extract_maps(query, extractor, root)
                    results[f'layer{stage}'] = self._predict_layer(support_maps, query_maps, labels, classes, layer)
                    results[f'layer{stage}']['backbone_history'] = backbone_history
                    results[f'layer{stage}']['refinement_history'] = refinement_history
        return results