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
from source.resnet18 import load_resnet18, make_layer_trainable, extract_features
# from source.loss import PrototypeContrastiveLoss
# from sklearn.preprocessing import LabelEncoder
import pandas as pd
from source.similarity import weighted_label_average
from source._label_encoder import LabelEncoderWrapper
from source.dataloader import DataLoader as DLL
from source.augmentation import ImageAugmenter


def open_image(src, root=None):
    with Image.open(os.path.join(root, src) if root is not None else src) as img:
        return img.convert('RGB')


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


# class AGFSL(nn.Module):
#     def __init__(self, root='', device='cpu', way=5, backbone_epochs=5, lr=1e-4, epochs_per_layer=3, batch_size=8):
#         super().__init__()
#         self.root, self.device, self.way = root, torch.device(device), way
#         self.backbone_epochs, self.lr = backbone_epochs, lr
#         self.epochs_per_layer, self.batch_size = epochs_per_layer, batch_size
#         self.gap = nn.AdaptiveAvgPool2d((1, 1))
#         self.pool = nn.AdaptiveAvgPool2d((7, 7))
#         self.conv22, self.conv23, self.conv24 = ConvTo512(128), ConvTo512(256), ConvTo512(512)
#         self.fam2 = feature_adaptation_module(self.device)
#         self.fam3 = feature_adaptation_module(self.device)
#         self.fam4 = feature_adaptation_module(self.device)
#         self.cam2, self.cam3, self.cam4 = cam(), cam(), cam()
#         self.AGF, self.ATT = AdaptiveGatedFusion(), Attention()
#         self.transform = ResNet18_Weights.DEFAULT.transforms()
#         self.to(self.device)
#         self.LAYERS = [2, 3, 4]
#         self.loss_fn = nn.CrossEntropyLoss()
#         optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
class AGFSL(nn.Module):
    def __init__(self, root='', device='cpu', way=5, backbone_epochs=5,
                 lr=1e-4, epochs_per_layer=3, batch_size=8):
        super().__init__()
        self.root, self.device, self.way = root, torch.device(device), way
        self.backbone_epochs, self.lr = backbone_epochs, lr
        self.epochs_per_layer, self.batch_size = epochs_per_layer, batch_size

        self.gap  = nn.AdaptiveAvgPool2d((1, 1))
        self.pool = nn.AdaptiveAvgPool2d((7, 7))
        self.conv22, self.conv23, self.conv24 = ConvTo512(128), ConvTo512(256), ConvTo512(512)
        self.fam2 = feature_adaptation_module(self.device)
        self.fam3 = feature_adaptation_module(self.device)
        self.fam4 = feature_adaptation_module(self.device)
        self.cam2, self.cam3, self.cam4 = cam(), cam(), cam()
        self.AGF, self.ATT = AdaptiveGatedFusion(), Attention()
        self.transform = ResNet18_Weights.DEFAULT.transforms()
        self.LAYERS = [2, 3, 4]
        self.loss_fn = nn.CrossEntropyLoss()
        self.backbone = load_resnet18(pretrained=True, device=self.device)
        self.extractor = create_feature_extractor(
            self.backbone,
            return_nodes={"layer2": "layer2", "layer3": "layer3", "layer4": "layer4"},
        )
        self.to(self.device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def _extract(self, x):
        return self.extractor(x)

    def _layer_modules(self, layer):
        if layer == 2:
            return self.conv22, self.fam2, self.cam2
        if layer == 3:
            return self.conv23, self.fam3, self.cam3
        if layer == 4:
            return self.conv24, self.fam4, self.cam4
        raise ValueError('Expected layer index 0, 1 or 2.')

    # def _refine_tensor(self, R, layer):
        # conv2, fam, cam_mod = self._layer_modules(layer)
    def _refine_tensor(self, R, layer, conv2, fam, cam_mod):
        R = conv2(self.pool(R.to(self.device)))
        R = fam(R.permute(0, 2, 3, 1)).to(self.device)
        R = cam_mod(R).to(self.device)
        return self.ATT(R).to(self.device)
        # return self.ATT(R) if layer == 2 else R

    # def train_one_episode(self, support, query, use_root=True, epochs=5):
    #     for lay in self.LAYERS:
    #         conv2, fam, cam_mod = self._layer_modules(lay)
    #         backbone = load_resnet18(pretrained=True, device=self.device)
    #         make_layer_trainable(backbone, lay)
    #         self.optimizer = torch.optim.Adam(
    #             [p for p in self.parameters() if p.requires_grad], lr=self.lr
    #         )
    #         for epoch in range(epochs):
    #             episode_items = {}
    #             for index, row in support.iterrows():
    #                 row = dict(row)
    #                 z = extract_features(
    #                     self.backbone,
    #                     open_image(row['image_path']),
    #                     device=str(self.device),
    #                     grad=True,
    #                     extractor=self.extractor,
    #                 )
    #                 # print(z[f'layer{lay}'].shape)
    #                 # return
    #                 R = self._refine_tensor(z[f'layer{lay}'], lay, conv2, fam, cam_mod)
    #                 # print(R.shape)
    #                 episode_items[index] = {
    #                     'actual_label': row['label'],
    #                     'features': R
    #                 }

    #             ep_run_res={'actual_label' : [], 'predicted_label' : [], 'logits':[]} 

    #             for index, row in query.iterrows():
    #                 row = dict(row)
    #                 z = extract_features(
    #                     self.backbone,
    #                     open_image(row['image_path'], root=self.root),
    #                     device=str(self.device),
    #                     grad=True,
    #                     extractor=self.extractor,
    #                 )
    #                 R = self._refine_tensor(z[f'layer{lay}'], lay, conv2, fam, cam_mod)
    #                 res = weighted_label_average(R, episode_items)
    #                 # print(res['weighted_label'], row['label'])
    #                 # for _ in res:
    #                 #     print(_, res[_])
    #                 # return

    #                 ep_run_res['actual_label'].append(row['label'])
    #                 ep_run_res['predicted_label'].append(res['weighted_label'])

    #                 similarities = res['class_similarities']

    #                 if isinstance(similarities, dict):
    #                     similarities = list(similarities.values())

    #                 similarities = [
    #                     s if isinstance(s, torch.Tensor)
    #                     else torch.tensor(s, dtype=torch.float32, device=self.device)
    #                     for s in similarities
    #                 ]

    #                 ep_run_res['logits'].append(torch.stack(similarities))

    #             logits = torch.stack(ep_run_res['logits']).to(self.device)

    #             labels = torch.tensor(
    #                 ep_run_res['actual_label'],
    #                 dtype=torch.long,
    #                 device=self.device
    #             )

    #             self.optimizer.zero_grad()

    #             loss = self.loss_fn(logits, labels)

    #             loss.backward()
    #             self.optimizer.step()

    #             print(f"layer{lay} epoch{epoch} loss={loss.item():.4f}")



    #             #     ep_run_res['actual_label'].append(row['label'])
    #             #     ep_run_res['predicted_label'].append(res['weighted_label'])
    #             #     k = [res['class_similarities'][_] for _ in res['class_similarities']]
    #             #     ep_run_res['logits'].append(k)
                    
    #             #     for ppp in ep_run_res['logits']:
    #             #         print(len(ppp), ppp)

    #             # logits = torch.tensor(ep_run_res['logits'], dtype=torch.float32).to(self.device)
    #             # labels = torch.tensor(ep_run_res['actual_label'], dtype=torch.long, device=self.device)
    #             # print(labels.shape)

    #             # loss = self.loss_fn(logits, labels)

    #             # self.optimizer.zero_grad()
    #             # loss.backward()
    #             # self.optimizer.step()

    #             # print(f"layer{lay} epoch{epoch} loss={loss.item():.4f}")
                
    #             return
                    
    def train_one_episode(self, support, query, use_root=True, epochs=50):
        ...
    
    # def train(self, support, query, use_root=True, epochs=5, ep_num=50):
    def train(self, root, way, shot, query_per_class, use_root=True, epochs=50, ep_num=100):
        for ep in range(ep_num):
            print(f"episode {ep}/{ep_num}:")
            DL = DLL(root=root, dataset_name='crop-disease-detection-dataset', way=way, shot=shot, query_per_class=query_per_class)
            support, query = DL.generate_episode()
            aug = ImageAugmenter(root=root, out_dir="support_temp", size=224)
            support_aug = aug.augment(support)
            enc = LabelEncoderWrapper('label')
            support = enc.fit_encode(support_aug)
            print(enc.mappings)
            query = enc.encode(query)
            # self.train_one_episode(support, query)

            for lay in [4]:
            # for lay in self.LAYERS:
                conv2, fam, cam_mod = self._layer_modules(lay)
                backbone = load_resnet18(pretrained=True, device=self.device)
                make_layer_trainable(backbone, lay)
                self.optimizer = torch.optim.Adam(
                    [p for p in self.parameters() if p.requires_grad], lr=self.lr
                )
                for epoch in range(epochs):
                    episode_items = {}
                    for index, row in support.iterrows():
                        row = dict(row)
                        z = extract_features(
                            self.backbone,
                            open_image(row['image_path']),
                            device=str(self.device),
                            grad=True,
                            extractor=self.extractor,
                        )
                        R = self._refine_tensor(z[f'layer{lay}'], lay, conv2, fam, cam_mod)
                        episode_items[index] = {
                            'actual_label': row['label'],
                            'features': R
                        }

                    ep_run_res = {'actual_label': [], 'predicted_label': [], 'logits': []}
                    accuracy = 0
                    for index, row in query.iterrows():
                        row = dict(row)
                        z = extract_features(
                            self.backbone,
                            open_image(row['image_path'], root=self.root),
                            device=str(self.device),
                            grad=True,
                            extractor=self.extractor,
                        )
                        R = self._refine_tensor(z[f'layer{lay}'], lay, conv2, fam, cam_mod)
                        res = weighted_label_average(R, episode_items)

                        ep_run_res['actual_label'].append(row['label'])
                        ep_run_res['predicted_label'].append(res['weighted_label'])
                        if row['label'] == res['weighted_label']:
                            accuracy+=1
                        

                        similarities = res['class_similarities']

                        if isinstance(similarities, dict):
                            similarities = list(similarities.values())

                        similarities = [
                            s if isinstance(s, torch.Tensor)
                            else torch.tensor(s, dtype=torch.float32, device=self.device)
                            for s in similarities
                        ]

                        ep_run_res['logits'].append(torch.stack(similarities))

                    logits = torch.stack(ep_run_res['logits']).to(self.device)

                    labels = torch.tensor(
                        ep_run_res['actual_label'],
                        dtype=torch.long,
                        device=self.device
                    )

                    self.optimizer.zero_grad()
                    loss = self.loss_fn(logits, labels)
                    loss.backward()
                    self.optimizer.step()

                    print(f"\tlayer{lay} epoch{epoch} loss={loss.item():.4f} accuracy={accuracy/len(ep_run_res['actual_label']):.4f} ({accuracy}/{len(ep_run_res['actual_label'])})")

            return loss.item()


