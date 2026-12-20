from copy import deepcopy
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from PIL import Image
from pathlib import Path
from torchvision.models.feature_extraction import create_feature_extractor
import pandas as pd

def build_resnet18_layer4_trainable(num_classes=5):
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    in_features = model.fc.in_features 
    model.fc = nn.Linear(in_features, num_classes)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer4[1].conv2.parameters():
        param.requires_grad = True
    # for param in model.layer4.parameters():
    #     param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True
    return model


def training_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


class ImagePathDataset(Dataset):
    def __init__(self, paths, labels, transform, root=None):
        self.paths = list(paths)
        self.labels = list(labels)
        self.transform = transform
        self.root = Path(root) if root is not None else None
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        src = Path(self.paths[idx])
        if self.root is not None and not src.is_absolute():
            src = self.root / src
        with Image.open(src) as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[idx]


# def fine_tune_resnet18(
#     df=pd.DataFrame([]),
#     root=None,
#     image_col="image_path",
#     label_col="label",
#     augmentation_col="augmentation",
#     num_classes=5,
#     epochs=10,
#     batch_size=16,
#     lr=1e-4,
#     weight_decay=1e-4,
#     seed=42,
#     device=None,
#     verbose=False,
#     checkpoint_path=None,
# ):
#     device = device or ("cuda" if torch.cuda.is_available() else "cpu")
#     torch.manual_seed(seed)

#     # --- labels -> ints
#     le = LabelEncoder()
#     y = le.fit_transform(df[label_col])

#     # --- split by augmentation column: augmented -> train, original -> test
#     # The column holds the augmentation METHOD name (e.g. 'crop', 'rotate', ...).
#     # Originals are marked with one of these sentinel values. Everything else is
#     # treated as an augmented sample.
#     aug_raw = df[augmentation_col]

#     ORIGINAL_VALUES = {
#         "original", "orig", "none", "None", "", None,
#         False, 0, "0", "false", "False", "no", "No",
#     }

#     def _is_original(v):
#         if pd.isna(v):
#             return True
#         return v in ORIGINAL_VALUES

#     is_orig = aug_raw.map(_is_original).to_numpy()
#     train_mask = ~is_orig   # augmented -> train
#     test_mask = is_orig     # original  -> test

#     # Sanity checks
#     if not train_mask.any():
#         raise ValueError(
#             f"No augmented rows found in '{augmentation_col}'. "
#             f"Unique values: {aug_raw.unique().tolist()}"
#         )
#     if not test_mask.any():
#         raise ValueError(
#             f"No original rows found in '{augmentation_col}'. "
#             f"Unique values: {aug_raw.unique().tolist()}"
#         )

#     X_train, y_train = df.loc[train_mask, image_col].tolist(), y[train_mask]
#     X_test, y_test = df.loc[test_mask, image_col].tolist(), y[test_mask]

#     # --- transforms
#     train_tf = training_transform()
#     test_tf = transforms.Compose([
#         transforms.Resize(256),
#         transforms.CenterCrop(224),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                              std=[0.229, 0.224, 0.225]),
#     ])

#     train_ds = ImagePathDataset(X_train, y_train, train_tf, root=root)
#     test_ds = ImagePathDataset(X_test, y_test, test_tf, root=root)

#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
#                               num_workers=4, pin_memory=True)
#     test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
#                              num_workers=4, pin_memory=True)

#     # --- model / optimizer / loss
#     model = build_resnet18_layer4_trainable(num_classes=num_classes).to(device)
#     trainable = [p for p in model.parameters() if p.requires_grad]
#     optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
#     criterion = nn.CrossEntropyLoss()

#     if verbose:
#         print(f"Trainable params: {sum(p.numel() for p in trainable):,}")
#         print(f"Unique '{augmentation_col}' values: {aug_raw.unique().tolist()}")
#         print(f"Train (augmented): {len(train_ds)}  "
#               f"Test (original): {len(test_ds)}  Device: {device}")

#     # --- training (no validation)
#     for epoch in range(epochs):
#         model.train()
#         # keep frozen BN layers in eval mode (only the unfrozen conv is trained)
#         for m in model.modules():
#             if isinstance(m, nn.BatchNorm2d):
#                 m.eval()

#         running_loss, correct, total = 0.0, 0, 0
#         for imgs, labels in train_loader:
#             imgs, labels = imgs.to(device), labels.to(device)

#             optimizer.zero_grad()
#             logits = model(imgs)
#             loss = criterion(logits, labels)
#             loss.backward()
#             optimizer.step()

#             running_loss += loss.item() * imgs.size(0)
#             correct += (logits.argmax(1) == labels).sum().item()
#             total += imgs.size(0)

#         train_loss = running_loss / total
#         train_acc = correct / total

#         if verbose:
#             print(
#                 f"Epoch {epoch+1:02d}/{epochs} | "
#                 f"train loss {train_loss:.4f} acc {train_acc:.4f}"
#             )

#     # --- final test evaluation
#     model.eval()
#     test_loss, test_correct, test_total = 0.0, 0, 0
#     with torch.no_grad():
#         for imgs, labels in test_loader:
#             imgs, labels = imgs.to(device), labels.to(device)
#             logits = model(imgs)
#             loss = criterion(logits, labels)

#             test_loss += loss.item() * imgs.size(0)
#             test_correct += (logits.argmax(1) == labels).sum().item()
#             test_total += imgs.size(0)

#     test_loss /= test_total
#     test_acc = test_correct / test_total
#     if verbose:
#         print(f"Test loss {test_loss:.4f} acc {test_acc:.4f}")

#     if checkpoint_path is not None:
#         torch.save(
#             {"model": model.state_dict(), "classes": list(le.classes_)},
#             checkpoint_path,
#         )

#     return model, le

def fine_tune_resnet18(
    df,
    root=None,
    image_col="image_path",
    label_col="label",
    num_classes=5,
    epochs=10,
    batch_size=16,
    lr=1e-4,
    weight_decay=1e-4,
    val_split=0.2,
    test_split=0.2,
    seed=42,
    device=None,
    verbose=False,
    checkpoint_path=None,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # --- labels -> ints
    le = LabelEncoder()
    y = le.fit_transform(df[label_col])
    if verbose:
        print(df[label_col].unique())

    # Split by original image, not augmentation: variants of the same image
    # must never appear in both training and validation/test sets.
    if "source_row" in df.columns:
        originals = df.drop_duplicates("source_row")
        groups = originals["source_row"].to_numpy()
        group_labels = le.transform(originals[label_col])
    else:
        groups = df.index.to_numpy()
        group_labels = y
    train_val_groups, test_groups, train_val_labels, _ = train_test_split(
        groups, group_labels, test_size=test_split, stratify=group_labels, random_state=seed
    )
    val_ratio = val_split / (1.0 - test_split)
    train_groups, val_groups = train_test_split(
        train_val_groups, test_size=val_ratio, stratify=train_val_labels,
        random_state=seed,
    )
    group_column = df["source_row"] if "source_row" in df.columns else df.index.to_series()
    train_mask = group_column.isin(train_groups).to_numpy()
    val_mask = group_column.isin(val_groups).to_numpy()
    test_mask = group_column.isin(test_groups).to_numpy()
    X_train, y_train = df.loc[train_mask, image_col].tolist(), y[train_mask]
    X_val, y_val = df.loc[val_mask, image_col].tolist(), y[val_mask]
    X_test, y_test = df.loc[test_mask, image_col].tolist(), y[test_mask]

    # --- transforms
    train_tf = training_transform()
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    # test uses same deterministic transform as val
    test_tf = val_tf

    train_ds = ImagePathDataset(X_train, y_train, train_tf, root=root)
    val_ds   = ImagePathDataset(X_val,   y_val,   val_tf,   root=root)
    test_ds  = ImagePathDataset(X_test,  y_test,  test_tf,  root=root)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

    # --- model / optimizer / loss
    model = build_resnet18_layer4_trainable(num_classes=num_classes).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    if verbose:
        print(f"Trainable params: {sum(p.numel() for p in trainable):,}")
        print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}  Device: {device}")

    best_acc = float("-inf")
    best_state = None
    for epoch in range(epochs):
        # ---- train
        model.train()
        # keep frozen BN layers in eval mode (only the unfrozen conv is trained)
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

        running_loss, correct, total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += imgs.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # ---- validate
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                loss = criterion(logits, labels)

                val_loss += loss.item() * imgs.size(0)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += imgs.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        if verbose:
            print(
                f"Epoch {epoch+1:02d}/{epochs} | "
                f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
                f"val loss {val_loss:.4f} acc {val_acc:.4f}"
            )

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if checkpoint_path is not None:
                torch.save(
                    {"model": best_state, "classes": list(le.classes_)},
                    checkpoint_path,
                )

    if verbose:
        print(f"Best val acc: {best_acc:.4f}")

    # ---- final test evaluation using best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    test_loss, test_correct, test_total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)

            test_loss += loss.item() * imgs.size(0)
            test_correct += (logits.argmax(1) == labels).sum().item()
            test_total += imgs.size(0)

    test_loss /= test_total
    test_acc = test_correct / test_total
    if verbose:
        print(f"Test loss {test_loss:.4f} acc {test_acc:.4f}")

    return model, le

def fine_tune_resnet18_on_support(base_model, support, *, root=None, epochs=5, batch_size=4, lr=1e-4, device='cpu'):
    if epochs < 0:
        raise ValueError('epochs must be nonnegative')
    if support.empty:
        raise ValueError('support must not be empty')

    model = deepcopy(base_model).to(device)
    labels = LabelEncoder().fit_transform(support['label'])
    model.fc = nn.Linear(model.fc.in_features, len(set(labels))).to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    for param in model.layer4[1].conv2.parameters():
        param.requires_grad_(True)
    for param in model.fc.parameters():
        param.requires_grad_(True)

    dataset = ImagePathDataset(support['image_path'], labels, training_transform(), root=root)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    for _ in range(epochs):
        model.train()
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        for images, targets in loader:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(images.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
    model.eval()
    return model


# def fine_tune_resnet18_on_support(
#     base_model,
#     support,
#     *,
#     root=None,
#     epochs=5,
#     batch_size=4,
#     lr=1e-4,
#     device="cpu",
#     augmentation_col="augmentation",
#     verbose=False,
# ):
#     if epochs < 0:
#         raise ValueError("epochs must be nonnegative")
#     if support.empty:
#         raise ValueError("support must not be empty")

#     # --- split by augmentation column: augmented -> train, original -> test
#     aug_raw = support[augmentation_col]

#     ORIGINAL_VALUES = {
#         "original", "orig", "none", "None", "", None,
#         False, 0, "0", "false", "False", "no", "No",
#     }

#     def _is_original(v):
#         if pd.isna(v):
#             return True
#         return v in ORIGINAL_VALUES

#     is_orig = aug_raw.map(_is_original).to_numpy()
#     train_mask = ~is_orig   # augmented -> train
#     test_mask = is_orig     # original  -> test

#     if not train_mask.any():
#         raise ValueError(
#             f"No augmented rows found in '{augmentation_col}'. "
#             f"Unique values: {aug_raw.unique().tolist()}"
#         )
#     if not test_mask.any():
#         raise ValueError(
#             f"No original rows found in '{augmentation_col}'. "
#             f"Unique values: {aug_raw.unique().tolist()}"
#         )

#     train_df = support.loc[train_mask].reset_index(drop=True)
#     test_df = support.loc[test_mask].reset_index(drop=True)

#     # --- label encoder fit on the whole support set so classes are consistent
#     le = LabelEncoder()
#     le.fit(support["label"])
#     y_train = le.transform(train_df["label"])
#     y_test = le.transform(test_df["label"])

#     # --- model: swap FC head to match number of classes in support
#     model = deepcopy(base_model).to(device)
#     model.fc = nn.Linear(model.fc.in_features, len(le.classes_)).to(device)

#     # freeze everything, then unfreeze last conv + fc
#     for param in model.parameters():
#         param.requires_grad_(False)
#     for param in model.layer4[1].conv2.parameters():
#         param.requires_grad_(True)
#     for param in model.fc.parameters():
#         param.requires_grad_(True)

#     # --- datasets / loaders
#     train_tf = training_transform()
#     test_tf = transforms.Compose([
#         transforms.Resize(256),
#         transforms.CenterCrop(224),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                              std=[0.229, 0.224, 0.225]),
#     ])

#     train_ds = ImagePathDataset(
#         train_df["image_path"].tolist(), y_train, train_tf, root=root
#     )
#     test_ds = ImagePathDataset(
#         test_df["image_path"].tolist(), y_test, test_tf, root=root
#     )

#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
#                               num_workers=0)
#     test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
#                              num_workers=0)

#     if verbose:
#         print(f"Train (augmented): {len(train_ds)}  "
#               f"Test (original): {len(test_ds)}  Device: {device}")
#         print(f"Unique '{augmentation_col}' values: {aug_raw.unique().tolist()}")

#     # --- optimizer
#     optimizer = torch.optim.AdamW(
#         (p for p in model.parameters() if p.requires_grad), lr=lr
#     )

#     # --- training (no validation)
#     for epoch in range(epochs):
#         model.train()
#         # keep frozen BN layers in eval mode
#         for module in model.modules():
#             if isinstance(module, nn.BatchNorm2d):
#                 module.eval()

#         running_loss, correct, total = 0.0, 0, 0
#         for images, targets in train_loader:
#             images, targets = images.to(device), targets.to(device)
#             optimizer.zero_grad()
#             logits = model(images)
#             loss = nn.functional.cross_entropy(logits, targets)
#             loss.backward()
#             optimizer.step()

#             running_loss += loss.item() * images.size(0)
#             correct += (logits.argmax(1) == targets).sum().item()
#             total += images.size(0)

#         if verbose:
#             print(
#                 f"Epoch {epoch+1:02d}/{epochs} | "
#                 f"train loss {running_loss/total:.4f} acc {correct/total:.4f}"
#             )

#     # --- final test evaluation on the original images
#     model.eval()
#     test_loss, test_correct, test_total = 0.0, 0, 0
#     with torch.no_grad():
#         for images, targets in test_loader:
#             images, targets = images.to(device), targets.to(device)
#             logits = model(images)
#             loss = nn.functional.cross_entropy(logits, targets)

#             test_loss += loss.item() * images.size(0)
#             test_correct += (logits.argmax(1) == targets).sum().item()
#             test_total += images.size(0)

#     if verbose and test_total > 0:
#         print(
#             f"Test loss {test_loss/test_total:.4f} "
#             f"acc {test_correct/test_total:.4f}"
#         )

#     return model


@torch.no_grad()
def extract_features(model, image, device="cpu", extractor=None):
    feature_model = extractor
    if feature_model is None:
        feature_model = create_feature_extractor(
            model,
            return_nodes={"layer2": "layer2", "layer3": "layer3", "layer4": "layer4"},
        ).to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            img = im.convert("RGB")
    else:
        img = image.convert("RGB")

    x = preprocess(img).unsqueeze(0).to(device)
    feats = feature_model(x)

    return feats["layer2"], feats["layer3"], feats["layer4"]