import math
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.feature_extraction import create_feature_extractor


# ============================================================
# Self-Attention
# ============================================================

class Attention(nn.Module):
    def __init__(self, dim: int = 512, skip: bool = True):
        super().__init__()

        self.dim = dim
        self.skip = skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D, N)

        q = k = v = x.transpose(1, 2)  # (B, N, D)

        attn = torch.softmax(
            q @ k.transpose(-2, -1) / math.sqrt(self.dim),
            dim=-1
        )  # (B, N, N)

        out = attn @ v  # (B, N, D)
        out = out.transpose(1, 2)  # (B, D, N)

        if self.skip:
            return out + x

        return out


# ============================================================
# Adaptive Gating Fusion
# ============================================================

class AdaptiveGatingFusion(nn.Module):
    def __init__(self, channels=512, num_branches=3, reduction=16):
        super().__init__()

        self.num_branches = num_branches

        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),

            nn.Conv2d(
                channels,
                channels // reduction,
                kernel_size=1,
                bias=False
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels // reduction,
                channels * num_branches,
                kernel_size=1,
                bias=True
            ),

            nn.Sigmoid()
        )

    def forward(self, *features):
        # Each feature: (B, C, H, W)

        stack = torch.stack(features, dim=1)
        # (B, N, C, H, W)

        B, N, C, H, W = stack.shape

        pooled = stack.mean(dim=1)
        # (B, C, H, W)

        weights = self.gate(pooled)
        # (B, C*N, 1, 1)

        weights = weights.view(B, N, C, 1, 1)

        weights = weights / (
            weights.sum(dim=1, keepdim=True) + 1e-6
        )

        fused = (stack * weights).sum(dim=1)
        # (B, C, H, W)

        return fused.flatten(2)
        # (B, C, H*W)


# ============================================================
# 2D Sinusoidal Positional Encoding
# ============================================================

def sinusoidal_2d(c, h, w, device=None, dtype=torch.float32):
    """
    Fixed 2D sine/cosine positional encoding.

    Returns:
        (1, C, H, W)

    C must be divisible by 4.
    """

    assert c % 4 == 0, "Channels must be divisible by 4."

    ys = torch.arange(
        h, dtype=dtype, device=device
    ).unsqueeze(1).expand(h, w)

    xs = torch.arange(
        w, dtype=dtype, device=device
    ).unsqueeze(0).expand(h, w)

    quarter = c // 4

    div = torch.exp(
        torch.arange(0, quarter, dtype=dtype, device=device)
        * (-math.log(10000.0) / quarter)
    )

    sin_y = torch.sin(ys.unsqueeze(-1) * div)
    cos_y = torch.cos(ys.unsqueeze(-1) * div)

    sin_x = torch.sin(xs.unsqueeze(-1) * div)
    cos_x = torch.cos(xs.unsqueeze(-1) * div)

    pe = torch.cat(
        [sin_y, cos_y, sin_x, cos_x],
        dim=-1
    )  # (H, W, C)

    return pe.permute(2, 0, 1).unsqueeze(0)


# ============================================================
# DataFrame Image Dataset
# ============================================================

class DataFrameImageDataset(Dataset):

    def __init__(self, dataframe, preprocess):
        self.df = dataframe.reset_index(drop=True)
        self.preprocess = preprocess

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image = Image.open(row["path"]).convert("RGB")

        image = self.preprocess(image)

        return image, idx


# ============================================================
# AGFSL Feature Extractor
# ============================================================

class AGFSLFeatureExtractor(nn.Module):

    def __init__(
        self,
        device=None,
        pretrained=True,
        pool_size=(7, 7),
        attention_skip=True
    ):
        super().__init__()

        self.pool_size = pool_size

        # ----------------------------------------------------
        # Device
        # ----------------------------------------------------

        if device is None:
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        self.device = torch.device(device)

        # ----------------------------------------------------
        # ResNet18
        # ----------------------------------------------------

        weights = (
            ResNet18_Weights.DEFAULT if pretrained else None
        )

        backbone = resnet18(weights=weights)

        # Freeze ALL ResNet18 parameters
        for param in backbone.parameters():
            param.requires_grad = False

        return_nodes = {
            "layer2": "R1",
            "layer3": "R2",
            "layer4": "R3"
        }

        self.extractor = create_feature_extractor(
            backbone,
            return_nodes=return_nodes
        )

        # Keep ResNet frozen and BatchNorm statistics fixed
        self.extractor.eval()

        # ----------------------------------------------------
        # Image preprocessing
        # ----------------------------------------------------

        # Use the standard ImageNet preprocessing associated
        # with ResNet18, even when pretrained=False.
        self.preprocess = ResNet18_Weights.DEFAULT.transforms()

        # ----------------------------------------------------
        # Adaptive pooling
        # ----------------------------------------------------

        self.pool = nn.AdaptiveAvgPool2d(pool_size)

        # ----------------------------------------------------
        # Feature projections
        # ----------------------------------------------------

        self.l1 = nn.Linear(128, 512, bias=True)
        self.l2 = nn.Linear(256, 512, bias=True)
        self.l3 = nn.Linear(512, 512, bias=True)

        # ----------------------------------------------------
        # Adaptive Gating Fusion
        # ----------------------------------------------------

        self.agf = AdaptiveGatingFusion(
            channels=512,
            num_branches=3
        )

        # ----------------------------------------------------
        # Post-fusion projection
        # ----------------------------------------------------

        self.la = nn.Linear(512, 512, bias=False)

        # ----------------------------------------------------
        # Self-attention
        # ----------------------------------------------------

        self.attention = Attention(
            dim=512,
            skip=attention_skip
        )

        # Move entire model to device
        self.to(self.device)

    # --------------------------------------------------------
    # Prevent ResNet from entering training mode
    # --------------------------------------------------------

    def train(self, mode=True):

        super().train(mode)

        # The backbone remains in evaluation mode.
        # All other modules follow the requested mode.
        self.extractor.eval()

        return self

    # --------------------------------------------------------
    # Prepare input image
    # --------------------------------------------------------

    def _prepare_image(self, image):

        # Image path
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")

        # PIL image
        if isinstance(image, Image.Image):

            image = self.preprocess(image)
            image = image.unsqueeze(0)

        # Tensor
        elif isinstance(image, torch.Tensor):

            if image.ndim == 3:
                image = image.unsqueeze(0)

            elif image.ndim != 4:
                raise ValueError(
                    "Tensor input must have shape "
                    "(C,H,W) or (B,C,H,W)."
                )

        else:
            raise TypeError(
                "Input must be a PIL image, image path, "
                "or torch.Tensor."
            )

        return image.to(self.device)

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    def forward(self, image):

        x = self._prepare_image(image)

        # ----------------------------------------------------
        # ResNet feature extraction
        # ----------------------------------------------------

        features = self.extractor(x)

        r1 = features["R1"]  # 128 channels
        r2 = features["R2"]  # 256 channels
        r3 = features["R3"]  # 512 channels

        # ----------------------------------------------------
        # Adaptive pooling
        # ----------------------------------------------------

        r1 = self.pool(r1)
        r2 = self.pool(r2)
        r3 = self.pool(r3)

        H, W = self.pool_size

        # ----------------------------------------------------
        # Positional encoding
        # ----------------------------------------------------

        r1 = r1 + sinusoidal_2d(
            r1.shape[1], H, W, r1.device, r1.dtype
        )

        r2 = r2 + sinusoidal_2d(
            r2.shape[1], H, W, r2.device, r2.dtype
        )

        r3 = r3 + sinusoidal_2d(
            r3.shape[1], H, W, r3.device, r3.dtype
        )

        # ----------------------------------------------------
        # Linear projections: channel dimensions -> 512
        # ----------------------------------------------------

        r1 = r1.permute(0, 2, 3, 1)
        r2 = r2.permute(0, 2, 3, 1)
        r3 = r3.permute(0, 2, 3, 1)

        r1 = self.l1(r1)
        r2 = self.l2(r2)
        r3 = self.l3(r3)

        r1 = r1.permute(0, 3, 1, 2)
        r2 = r2.permute(0, 3, 1, 2)
        r3 = r3.permute(0, 3, 1, 2)

        # ----------------------------------------------------
        # Adaptive Gating Fusion
        # ----------------------------------------------------

        r_fused = self.agf(r1, r2, r3)
        # (B, 512, H*W)

        # ----------------------------------------------------
        # Post-fusion projection
        # ----------------------------------------------------

        r_fused = r_fused.permute(0, 2, 1)
        r_fused = self.la(r_fused)
        r_fused = r_fused.permute(0, 2, 1)

        # ----------------------------------------------------
        # Self-attention
        # ----------------------------------------------------

        r_att = self.attention(r_fused)

        return r_att

    # --------------------------------------------------------
    # Extract embeddings from a DataFrame
    # --------------------------------------------------------

    def extract_dataframe(
        self,
        df,
        split=None,
        batch_size=32,
        num_workers=0,
        verbose=True
    ):
        """
        Extract embeddings for images listed in a DataFrame.

        Required columns:
            dataset, class, split, filename, path

        Parameters:
            df          : Pandas DataFrame
            split       : Optional split filter
            batch_size  : Images processed per batch
            num_workers : DataLoader workers
            verbose     : Print progress

        Returns:
            DataFrame containing original metadata and an
            'embedding' column.

            Each embedding has shape (512, H*W).
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if "path" not in df.columns:
            raise ValueError(
                "DataFrame must contain a 'path' column."
            )

        # ----------------------------------------------------
        # Filter split
        # ----------------------------------------------------

        if split is not None:

            if "split" not in df.columns:
                raise ValueError(
                    "DataFrame must contain a 'split' column "
                    "to filter by split."
                )

            df = df[df["split"] == split].copy()

        df = df.reset_index(drop=True)

        if len(df) == 0:
            raise ValueError(
                "No images found in the selected DataFrame."
            )

        # ----------------------------------------------------
        # Create DataLoader
        # ----------------------------------------------------

        dataset = DataFrameImageDataset(
            df,
            self.preprocess
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers
        )

        embeddings = [None] * len(df)

        # ----------------------------------------------------
        # Inference mode for feature extraction
        # ----------------------------------------------------

        was_training = self.training

        self.eval()

        with torch.no_grad():

            for batch_images, batch_indices in loader:

                batch_images = batch_images.to(self.device)

                batch_features = self.forward(batch_images)

                batch_features = batch_features.cpu()

                for feature, idx in zip(
                    batch_features,
                    batch_indices.tolist()
                ):

                    embeddings[idx] = feature.numpy()

        # Restore previous mode
        self.train(was_training)

        # ----------------------------------------------------
        # Attach embeddings to DataFrame
        # ----------------------------------------------------

        df["embedding"] = embeddings

        if verbose:

            print(
                f"Extracted features for {len(df)} images."
            )

            print(
                f"Embedding shape: {embeddings[0].shape}"
            )

        return df


class GaussianGCN(nn.Module):
    """Refine image feature maps with Gaussian-weighted graph convolution.

    Each image is a node; its entire (C, H*W) attention map is the node
    feature. A shared channel projection preserves the spatial dimensions.
    """

    def __init__(self, channels=512, layers=2):
        super().__init__()
        self.projections = nn.ModuleList(
            nn.Conv1d(channels, channels, kernel_size=1) for _ in range(layers)
        )

    @staticmethod
    def adjacency(features):
        # Compute distances over each image's whole attention map. A detached
        # batch-dependent bandwidth keeps the Gaussian useful across scales.
        nodes = features.flatten(start_dim=1).float()
        distances = torch.cdist(nodes, nodes, p=2).square()
        if len(nodes) > 1:
            pairs = distances[torch.triu_indices(
                len(nodes), len(nodes), offset=1, device=nodes.device
            ).unbind()]
            bandwidth = pairs.median().detach().clamp_min(1e-6)
        else:
            bandwidth = distances.new_tensor(1.0)

        weights = torch.exp(-distances / bandwidth)
        degree = weights.sum(dim=1).clamp_min(1e-6)
        scale = degree.rsqrt()
        return (scale[:, None] * weights * scale[None, :]).to(features.dtype)

    def forward(self, attention_maps):
        adjacency = self.adjacency(attention_maps)
        features = attention_maps
        for projection in self.projections:
            neighbors = torch.einsum("ij,jcn->icn", adjacency, features)
            features = features + torch.relu(projection(neighbors))
        return features


class AGFSLGCNClassifier(nn.Module):
    """Classify an image graph while retaining a refined map per image.

    Pass support and query images together to create one graph; forward
    returns (refined_maps, logits), both ordered like the input images.
    """

    def __init__(self, way, device=None, pretrained=True, pool_size=(7, 7)):
        super().__init__()
        if way < 1:
            raise ValueError("way must be positive")
        self.encoder = AGFSLFeatureExtractor(
            device=device, pretrained=pretrained, pool_size=pool_size
        )
        self.preprocess = self.encoder.preprocess
        self.gcn = GaussianGCN(channels=512)
        self.classifier = nn.Linear(512, way)
        self.device = self.encoder.device
        self.to(self.device)

    def forward(self, images):
        attention_maps = self.encoder(images)
        refined_maps = self.gcn(attention_maps)
        logits = self.classifier(refined_maps.mean(dim=-1))
        return refined_maps, logits
