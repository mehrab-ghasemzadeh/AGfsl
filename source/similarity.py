import torch
import torch.nn.functional as F


# def cosine_similarity_to_dict(query, feature_dict):
#     """
#     Compute cosine similarity between a query vector and all feature vectors
#     in a nested dict.

#     Args:
#         query: torch.Tensor of shape [1, 512] (or [512]).
#         feature_dict: dict[int, dict] where each value has:
#             - 'actual_label': any label
#             - 'features': torch.Tensor of shape [1, 512] (or [512])

#     Returns:
#         dict[int, dict] with the same keys, each containing:
#             - 'actual_label': original label
#             - 'similarity': float cosine similarity with query
#             - (optionally) 'features': original vector
#         Also returns a sorted list of (key, similarity) pairs if you want ranking.
#     """
#     # Normalize query once
#     q = query.reshape(-1).float()
#     q = F.normalize(q, p=2, dim=0)

#     results = {}
#     for key, item in feature_dict.items():
#         vec = item['features'].reshape(-1).float()
#         vec = F.normalize(vec, p=2, dim=0)
#         sim = torch.dot(q, vec).item()  # scalar in [-1, 1]
#         results[key] = {
#             'actual_label': item['actual_label'],
#             'similarity': sim,
#             'features': item['features'],
#         }

#     return results


# def ranked_similarities(query, feature_dict):
#     """Return list of (key, similarity, actual_label) sorted by similarity desc."""
#     sims = cosine_similarity_to_dict(query, feature_dict)
#     ranked = sorted(
#         ((k, v['similarity'], v['actual_label']) for k, v in sims.items()),
#         key=lambda x: x[1],
#         reverse=True,
#     )
#     return ranked



def weighted_label_average(query, feature_dict, temperature=1.0, normalize_weights=True):
    device = query.device  # <-- use the query's device as the target

    q = query.reshape(-1).float().to(device)
    q = F.normalize(q, p=2, dim=0)

    keys = list(feature_dict.keys())
    labels = torch.tensor(
        [float(feature_dict[k]['actual_label']) for k in keys],
        dtype=torch.float32,
        device=device,          # <-- create on same device
    )
    feats = torch.stack(
        [feature_dict[k]['features'].reshape(-1) for k in keys]
    ).float().to(device)        # <-- move features to same device
    feats = F.normalize(feats, p=2, dim=1)

    sims = feats @ q  # [N] cosine similarities in [-1, 1]

    if normalize_weights:
        logits = sims / temperature
        weights = F.softmax(logits, dim=0)
    else:
        weights = sims.clamp(min=0)
        if weights.sum() > 0:
            weights = weights / weights.sum()
        else:
            weights = torch.ones_like(weights) / weights.numel()

    weighted_label = (weights * labels).sum().item()

    return {
        'weighted_label': weighted_label,
        'weights': {k: w.item() for k, w in zip(keys, weights)},
        'similarities': {k: s.item() for k, s in zip(keys, sims)},
    }





# def weighted_label_average(query, feature_dict, temperature=1.0, normalize_weights=True):
#     """
#     Group feature_dict items by 'actual_label', average similarity per class,
#     then compute a similarity-weighted average of class labels using the
#     class-level similarity scores as weights.

#     Args:
#         query: torch.Tensor [1, 512] or [512].
#         feature_dict: dict[int, dict] with keys 'actual_label' (numeric) and
#                       'features' (torch.Tensor [1, 512] or [512]).
#         temperature: float; divides class similarities before softmax weighting.
#         normalize_weights: if True, softmax(class_sims / temperature).
#                            if False, use relu(class_sims) renormalized.

#     Returns:
#         dict with:
#             - 'weighted_label': float, similarity-weighted average class label
#             - 'class_weights': dict[class_label, weight]
#             - 'class_similarities': dict[class_label, avg_similarity]
#             - 'similarities': dict[key, similarity] (per-item, for debugging)
#     """
#     device = query.device

#     q = query.reshape(-1).float().to(device)
#     q = F.normalize(q, p=2, dim=0)

#     keys = list(feature_dict.keys())
#     labels = torch.tensor(
#         [float(feature_dict[k]['actual_label']) for k in keys],
#         dtype=torch.float32,
#         device=device,
#     )
#     feats = torch.stack(
#         [feature_dict[k]['features'].reshape(-1) for k in keys]
#     ).float().to(device)
#     feats = F.normalize(feats, p=2, dim=1)

#     sims = feats @ q  # [N] per-item cosine similarities

#     # --- Group by class and average similarity per class ---
#     unique_classes = torch.unique(labels)  # sorted class ids
#     class_sims = []
#     for c in unique_classes:
#         mask = labels == c
#         class_sims.append(sims[mask].mean())
#     class_sims = torch.stack(class_sims)  # [C]

#     # --- Weights from class-level similarities ---
#     if normalize_weights:
#         weights = F.softmax(class_sims / temperature, dim=0)
#     else:
#         weights = class_sims.clamp(min=0)
#         if weights.sum() > 0:
#             weights = weights / weights.sum()
#         else:
#             weights = torch.ones_like(weights) / weights.numel()

#     weighted_label = (weights * unique_classes).sum().item()

#     return {
#         'weighted_label': weighted_label,
#         'class_weights': {int(c.item()): w.item() for c, w in zip(unique_classes, weights)},
#         'class_similarities': {int(c.item()): s.item() for c, s in zip(unique_classes, class_sims)},
#         'similarities': {k: s.item() for k, s in zip(keys, sims)},
#     }

def weighted_label_average(query, feature_dict, temperature=1.0, normalize_weights=True):
    device = query.device
    q = query.reshape(-1).float().to(device)
    q = F.normalize(q, p=2, dim=0)

    keys = list(feature_dict.keys())
    labels = torch.tensor(
        [float(feature_dict[k]['actual_label']) for k in keys],
        dtype=torch.float32,
        device=device
    )

    feats = torch.stack(
        [feature_dict[k]['features'].reshape(-1) for k in keys]
    ).float().to(device)

    feats = F.normalize(feats, p=2, dim=1)
    sims = feats @ q

    unique_classes = torch.unique(labels)
    class_sims = []

    for c in unique_classes:
        mask = labels == c
        class_sims.append(sims[mask].mean())

    class_sims = torch.stack(class_sims)

    if normalize_weights:
        weights = F.softmax(class_sims / temperature, dim=0)
    else:
        weights = class_sims.clamp(min=0)
        weights = weights / weights.sum().clamp(min=1e-12)

    weighted_label = (weights * unique_classes).sum()

    return {
        'weighted_label': weighted_label.item(),
        'class_weights': {
            int(c.item()): w.detach().item()
            for c, w in zip(unique_classes, weights)
        },
        'class_similarities': {
            int(c.item()): s
            for c, s in zip(unique_classes, class_sims)
        },
        'similarities': {
            k: s.detach().item()
            for k, s in zip(keys, sims)
        }
    }
