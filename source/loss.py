import torch
import torch.nn as nn
import torch.nn.functional as F

class PrototypeContrastiveLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, margin=0.3):
        super().__init__()
        self.alpha, self.beta, self.margin = alpha, beta, margin

    def forward(self, query, prototypes, labels):
        if query.ndim == 1:
            query = query.unsqueeze(0)
        if prototypes.ndim == 3 and prototypes.shape[1] == 1:
            prototypes = prototypes.squeeze(1)
        prototypes = prototypes.to(query)
        labels = torch.as_tensor(labels, device=query.device, dtype=torch.long).reshape(-1)
        if query.ndim != 2 or prototypes.ndim != 2 or query.shape[1] != prototypes.shape[1]:
            raise ValueError('Expected query [B,D] and prototypes [N,D].')
        if labels.numel() != query.shape[0] or (labels < 0).any() or (labels >= len(prototypes)).any():
            raise ValueError('Invalid prototype indices.')
        similarities = F.normalize(query, dim=-1) @ F.normalize(prototypes, dim=-1).T
        positive = (1 - similarities.gather(1, labels[:, None])).mean()
        mask = torch.ones_like(similarities, dtype=torch.bool)
        mask.scatter_(1, labels[:, None], False)
        negatives = similarities[mask]
        negative = F.relu(negatives - self.margin).mean() if negatives.numel() else similarities.new_zeros(())
        return self.alpha * positive + self.beta * negative

