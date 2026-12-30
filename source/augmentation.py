# from pathlib import Path
# import pandas as pd
# from PIL import Image
# from torchvision import transforms

# class ImageAugmenter:
#     DEFAULT_VARIANTS = ("crop", "flip", "crop_flip", "color")
#     def __init__(
#         self,
#         out_dir: str = "support_temp",
#         size: int = 224,
#         variants: tuple = DEFAULT_VARIANTS,
#         image_col: str = "image_path",
#         keep_original: bool = True,
#         overwrite: bool = True,
#         seed: int | None = None,
#         root: str | Path | None = None,
#     ):
#         self.out_dir = Path(out_dir)
#         self.size = size
#         self.image_col = image_col
#         self.keep_original = keep_original
#         self.overwrite = overwrite
#         self.seed = seed
#         self.root = Path(root) if root is not None else None

#         self.transforms = self._build_transforms(size)
#         unknown = set(variants) - set(self.transforms)
#         if unknown:
#             raise ValueError(
#                 f"Unknown variants {unknown}. "
#                 f"Available: {sorted(self.transforms)}"
#             )
#         self.variants = tuple(variants)
#         self.out_dir.mkdir(parents=True, exist_ok=True)

#     def _build_transforms(self, size: int) -> dict:
#         return {
#             "crop": transforms.Compose([
#                 transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
#                 transforms.ToTensor(),
#             ]),
#             "flip": transforms.Compose([
#                 transforms.Resize((size, size)),
#                 transforms.RandomHorizontalFlip(p=1.0),
#                 transforms.ToTensor(),
#             ]),
#             "crop_flip": transforms.Compose([
#                 transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
#                 transforms.RandomHorizontalFlip(p=1.0),
#                 transforms.ToTensor(),
#             ]),
#             "color": transforms.Compose([
#                 transforms.Resize((size, size)),
#                 transforms.RandomHorizontalFlip(),
#                 transforms.ColorJitter(
#                     brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05
#                 ),
#                 transforms.ToTensor(),
#             ]),
#         }

#     def augment(self, df: pd.DataFrame) -> pd.DataFrame:
#         """Augment every row in `df`; return a new dataframe."""
#         if self.image_col not in df.columns:
#             raise ValueError(f"Dataframe must contain a {self.image_col!r} column.")
#         self.out_dir.mkdir(parents=True, exist_ok=True)
#         if self.seed is not None:
#             import torch
#             torch.manual_seed(self.seed)
#         rows = []
#         for idx, row in df.iterrows():
#             rows.extend(self._augment_row(idx, row))
#         return pd.DataFrame(rows).reset_index(drop=True)

#     def _augment_row(self, idx, row):
#         src = Path(row[self.image_col])
#         if self.root is not None and not src.is_absolute():
#             src = self.root / src
#         if not src.exists():
#             raise FileNotFoundError(f"Image not found: {src}")
#         img = Image.open(src).convert("RGB")
#         stem = src.stem
#         out_rows = []
#         if self.keep_original:
#             orig = row.to_dict()
#             orig.update({
#                 "aug_image_path": None,
#                 "augmentation": "original",
#                 "source_row": idx,
#             })
#             out_rows.append(orig)
#         for name in self.variants:
#             aug_path = self.out_dir / f"{stem}__{name}.png"
#             if aug_path.exists() and not self.overwrite:
#                 pass
#             else:
#                 aug = transforms.functional.to_pil_image(
#                     self.transforms[name](img)
#                 )
#                 aug.save(aug_path)
#             new_row = row.to_dict()
#             new_row.update({
#                 "aug_image_path": str(aug_path),
#                 "augmentation": name,
#                 "source_row": idx,
#             })
#             out_rows.append(new_row)
#         return out_rows


from pathlib import Path
import pandas as pd
from PIL import Image
from torchvision import transforms


class ImageAugmenter:
    DEFAULT_VARIANTS = ("crop", "flip", "crop_flip", "color")

    def __init__(
        self,
        out_dir: str = "support_temp",
        size: int = 224,
        variants: tuple = DEFAULT_VARIANTS,
        image_col: str = "image_path",
        keep_original: bool = True,
        overwrite: bool = True,
        seed: int | None = None,
        root: str | Path | None = None,
    ):
        self.out_dir = Path(out_dir)
        self.size = size
        self.image_col = image_col
        self.keep_original = keep_original
        self.overwrite = overwrite
        self.seed = seed
        self.root = Path(root) if root is not None else None

        self.transforms = self._build_transforms(size)
        unknown = set(variants) - set(self.transforms)
        if unknown:
            raise ValueError(
                f"Unknown variants {unknown}. "
                f"Available: {sorted(self.transforms)}"
            )
        self.variants = tuple(variants)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _build_transforms(self, size: int) -> dict:
        return {
            "crop": transforms.Compose([
                transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
                transforms.ToTensor(),
            ]),
            "flip": transforms.Compose([
                transforms.Resize((size, size)),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
            ]),
            "crop_flip": transforms.Compose([
                transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
            ]),
            "color": transforms.Compose([
                transforms.Resize((size, size)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(
                    brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05
                ),
                transforms.ToTensor(),
            ]),
        }

    def augment(self, df: pd.DataFrame) -> pd.DataFrame:
        """Augment every row in `df`; return a new dataframe.

        The output has a SINGLE path column (`image_col`, i.e. `image_path` by
        default) that holds, for every row, the path of the image that row now
        refers to: the original path for `"original"` rows, and the saved
        augmented file's path for augmented rows. The `augmentation` column
        marks which variant each row is, and `source_row` records the index of
        the originating row in the input dataframe.
        """
        if self.image_col not in df.columns:
            raise ValueError(f"Dataframe must contain a {self.image_col!r} column.")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.seed is not None:
            import torch
            torch.manual_seed(self.seed)
        rows = []
        for idx, row in df.iterrows():
            rows.extend(self._augment_row(idx, row))
        return pd.DataFrame(rows).reset_index(drop=True)

    def _augment_row(self, idx, row):
        src = Path(row[self.image_col])
        if self.root is not None and not src.is_absolute():
            src = self.root / src
        if not src.exists():
            raise FileNotFoundError(f"Image not found: {src}")
        img = Image.open(src).convert("RGB")
        stem = src.stem
        out_rows = []
        if self.keep_original:
            orig = row.to_dict()
            orig.update({
                self.image_col: str(src),
                "augmentation": "original",
                "source_row": idx,
            })
            out_rows.append(orig)
        for name in self.variants:
            aug_path = self.out_dir / f"{stem}__{name}.png"
            if not (aug_path.exists() and not self.overwrite):
                aug = transforms.functional.to_pil_image(
                    self.transforms[name](img)
                )
                aug.save(aug_path)
            new_row = row.to_dict()
            new_row.update({
                self.image_col: str(aug_path),
                "augmentation": name,
                "source_row": idx,
            })
            out_rows.append(new_row)
        return out_rows 

