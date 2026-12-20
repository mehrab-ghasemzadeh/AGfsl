import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import math
import numpy as np
from source.resnet18 import extract_features, build_resnet18_layer4_trainable, fine_tune_resnet18
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.feature_extraction import create_feature_extractor
import os

def open_image(src, root=None):
    if not root == None:
        return Image.open(os.path.join(root, src)).convert("RGB")
    return Image.open(src).convert("RGB")

class ConvTo512(nn.Module):
    def __init__(self, kernel_size: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.conv = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C = x.shape[1]
        if self.conv is None or self.conv.in_channels != C:
            self.conv = nn.Conv2d(C, 512, self.kernel_size, padding=self.padding).to(x.device, x.dtype)
        return self.conv(x)

class cam(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.CAM_l1 = nn.Linear(512, 384)
        self.CAM_l2 = nn.Linear(384, 512)

    def forward(self, tensor):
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

class feature_adaptation_module(nn.Module):
    def __init__(self, device, init_dim=512, hidden_dim=256):
        super().__init__()
        self.device = device
        self.cam = cam().to(self.device)
        self.l1 = nn.Linear(init_dim, hidden_dim, bias=True)
        self.l2 = nn.Linear(hidden_dim, init_dim, bias=True)

    def forward(self, x):
        z = self.cam(x)
        z = self.l1(z)
        z = self.l2(z)
        z = z.unsqueeze(1).unsqueeze(1)
        return x * z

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
        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.dim)
        attention = scores.softmax(dim=-1)
        out = (attention @ v).squeeze(-1)
        if skip:
            return x + out
        return out

class AdaptiveGatedFusion(nn.Module):
    def __init__(self, channels=512):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(channels * 3, channels),
            nn.ReLU(),
            nn.Linear(channels, 3)
        )
    def forward(self, r1, r2, r3):
        g = torch.cat([r1, r2, r3], dim=1)
        weights = torch.softmax(self.gate(g), dim=1)
        w1 = weights[:, 0:1]
        w2 = weights[:, 1:2]
        w3 = weights[:, 2:3]
        r_fused = w1 * r1 + w2 * r2 + w3 * r3
        return r_fused

class AGFSL(nn.Module):
    def __init__(self, root="", device="cpu", way=5, backbone_epochs=5, lr=1e-4):
        super().__init__()
        self.root = root
        self.device = device

        self.way = way
        self.backbone_epochs = backbone_epochs
        self.lr=lr

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.pool = nn.AdaptiveAvgPool2d((7, 7))
        self.conv22 = ConvTo512().to(self.device)
        self.conv23 = ConvTo512().to(self.device)
        self.conv24 = ConvTo512().to(self.device)
        self.fam2 = feature_adaptation_module(self.device).to(self.device)
        self.fam3 = feature_adaptation_module(self.device).to(self.device)
        self.fam4 = feature_adaptation_module(self.device).to(self.device)
        self.cam2 = cam().to(self.device)
        self.cam3 = cam().to(self.device)
        self.cam4 = cam().to(self.device)
        self.AGF = AdaptiveGatedFusion().to(self.device)
        self.ATT = Attention().to(self.device)

    def calculate_class_prototypes(self, class_members):
        class_prototypes = {}
        for cls in class_members:
            class_prototypes[cls] = torch.from_numpy(sum(class_members[cls])/len(class_members[cls]))
        return class_prototypes

    def cosine_similarity(self, tensor1: torch.Tensor, tensor2: torch.Tensor) -> torch.Tensor:
        if tensor1.shape != (1, 512) or tensor2.shape != (1, 512):
            raise ValueError(f"Expected tensors of shape (1, 512), got {tensor1.shape} and {tensor2.shape}")
        tensor1 = tensor1.to('cpu').float()
        tensor2 = tensor2.to('cpu').float()
        return F.cosine_similarity(tensor1, tensor2, dim=1).squeeze()

    def process_and_remove(self, df, idx):
        df = df.drop(index=idx, inplace=False)
        return df

    def refine_features(self, row, use_root, backbone):
        img = open_image(row['image_path'], self.root if use_root else None)
        r2, r3, r4 = extract_features(backbone, img, self.device)
        r2, r3, r4 = self.pool(r2), self.pool(r3), self.pool(r4)
        r2, r3, r4 = self.conv22(r2), self.conv23(r3), self.conv24(r4)
        # return self.gap(r4).squeeze(-1).squeeze(-1)
        return self.cam4(r4.permute([0, 2, 3, 1]))
        r2, r3, r4 = self.fam2(r2.permute([0, 2, 3, 1])), self.fam3(r3.permute([0, 2, 3, 1])), self.fam4(r4.permute([0, 2, 3, 1]))
        r2, r3, r4 = self.cam2(r2), self.cam3(r3), self.cam4(r4)
        R = self.AGF(r2, r3, r4)
        R = self.ATT(R)
        return R

    def forward(self, support, query, use_root=True, backbone=None, ckpt_path=None):
        resnet, _ = fine_tune_resnet18(df=support, root=None, num_classes=self.way, epochs=self.backbone_epochs, lr=self.lr, device=self.device, verbose=True, checkpoint_path=ckpt_path)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        resnet.load_state_dict(ckpt["model"])
        classes = ckpt["classes"]

        for idx, row in support.iterrows():
            support_class_members = {}
            scm = {}
            df = self.process_and_remove(support, idx)
            for idx_, row_ in df.iterrows():
                if row_['label'] not in support_class_members:
                    support_class_members[row_['label']] = []
                R = self.refine_features(row_, use_root, resnet)
                support_class_members[row_['label']].append(R.detach().cpu().numpy())
                scm[R] = row_['label']
            support_class_members = {k: np.stack(v) for k, v in support_class_members.items()}
            support_class_prototypes = self.calculate_class_prototypes(support_class_members)


            R = self.refine_features(row, use_root, resnet)

            sims, clss = [], []
            for cls in support_class_prototypes:
                clss.append(cls)
                sims.append(self.cosine_similarity(R, support_class_prototypes[cls]))
            print(idx, row['label'], sep="\t")
            sims_sm = torch.softmax(torch.tensor(sims), dim=0)
            for i, j, k in zip(clss, sims, sims_sm):
                print(j, k, i, sep="\t")
            # print(idx, sims_sm)
            # for e in scm:
            #     print(scm[e], end='\t:\t')
            #     print(self.cosine_similarity(e, R))
            # return





    # def forward(self, support, query, use_root=True, backbone=None):
    #     support_class_members = {}
    #     scm = {}
    #     for idx, row in support.iterrows():
    #         if row['label'] not in support_class_members:
    #             support_class_members[row['label']] = []
    #         img = open_image(row['image_path'], self.root if use_root else None)
    #         r2, r3, r4 = extract_features(backbone, img, self.device)
    #         r2, r3, r4 = self.pool(r2), self.pool(r3), self.pool(r4)
    #         r2, r3, r4 = self.conv22(r2), self.conv23(r3), self.conv24(r4)
    #         r2, r3, r4 = self.fam2(r2.permute([0, 2, 3, 1])), self.fam3(r3.permute([0, 2, 3, 1])), self.fam4(r4.permute([0, 2, 3, 1]))
    #         r2, r3, r4 = self.cam2(r2), self.cam3(r3), self.cam4(r4)
    #         R = self.AGF(r2, r3, r4)
    #         R = self.ATT(R)
    #         # R = self.ATT(r4)
    #         support_class_members[row['label']].append(R.detach().cpu().numpy())
    #         scm[R] = row['label']
    #     support_class_members = {k: np.stack(v) for k, v in support_class_members.items()}
    #     support_class_prototypes = self.calculate_class_prototypes(support_class_members)
        
    #     # for idx, row in query.iterrows():
    #     #     if row['label'] not in support_class_members:
    #     #         support_class_members[row['label']] = []
    #     #     img = open_image(row['image_path'], self.root)
    #     #     r2, r3, r4 = extract_features(backbone, img, self.device)
    #     #     r2, r3, r4 = self.pool(r2), self.pool(r3), self.pool(r4)
    #     #     r2, r3, r4 = self.conv22(r2), self.conv23(r3), self.conv24(r4)
    #     #     r2, r3, r4 = self.fam2(r2.permute([0, 2, 3, 1])), self.fam3(r3.permute([0, 2, 3, 1])), self.fam4(r4.permute([0, 2, 3, 1]))
    #     #     r2, r3, r4 = self.cam2(r2), self.cam3(r3), self.cam4(r4)
    #     #     R = self.AGF(r2, r3, r4)
    #     #     R = self.ATT(R)
    #     #     # R = self.ATT(r4)

    #     #     sims, clss = [], []
    #     #     for cls in support_class_prototypes:
    #     #         # print(cls, end='\t:\t')
    #     #         # print(self.cosine_similarity(R, support_class_prototypes[cls]))
    #     #         clss.append(cls)
    #     #         sims.append(self.cosine_similarity(R, support_class_prototypes[cls]))
    #     #     print(row['label'])
    #     #     sims_sm = torch.softmax(torch.tensor(sims), dim=0)
    #     #     for i, j, k in zip(clss, sims, sims_sm):
    #     #         print(j, k, i, sep="\t")
    #     #     # for e in scm:
    #     #     #     print(scm[e], end='\t:\t')
    #     #     #     print(self.cosine_similarity(e, R))
    #     #     return





class model_info():
    def __init__(self):
        self.model = AGFSL()
    def get_model_info(self, save_path = None):
        if save_path == None:
            return self.model
        with open(save_path, 'w') as txt_file:
            txt_file.write(f"{self.model}")
    def get_parameters_count(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)



        # self.conv21
        # self.l2 = nn.Linear(128, 512, bias=True)
        # self.l3 = nn.Linear(256, 512, bias=True)
        # self.l4 = nn.Linear(512, 512, bias=True)
        # self.AGF = AdaptiveGatingFusion()
        # self.ATT = Attention(dim=512)
        # self.pool = nn.AdaptiveAvgPool2d((7, 7))
        # self.CAM_l1 = nn.Linear(512, 384)
        # self.CAM_l2 = nn.Linear(384, 512)
        # self.root = root
        # self.device = device


    # def refine_features(self, image):
    #     ...

