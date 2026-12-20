from pathlib import Path

import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet18_Weights


class ProgressiveResNet18(nn.Module):

    def __init__(
        self,
        num_classes=5,
        checkpoint_dir="./checkpoints",
        device=None,
        train_full_layer=False
    ):
        super().__init__()

        self.num_classes = num_classes
        self.train_full_layer = train_full_layer

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)

        self._reset_fc()
        self._freeze_all()

        self.current_layer = None

        self.to(self.device)
        self.eval()

    # --------------------------------------------------
    # Forward
    # --------------------------------------------------

    def forward(self, x):
        return self.model(x)

    # --------------------------------------------------
    # Internal utilities
    # --------------------------------------------------

    def _reset_fc(self):
        in_features = self.model.fc.in_features

        self.model.fc = nn.Linear(
            in_features,
            self.num_classes
        ).to(self.device)

    def _freeze_all(self):
        for param in self.model.parameters():
            param.requires_grad = False

    def _checkpoint_path(self, layer):
        return self.checkpoint_dir / f"resnet18_layer{layer}.pth"

    def _freeze_batchnorm(self):
        for module in self.model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    def _load_checkpoint(self, layer):
        path = self._checkpoint_path(layer)

        if not path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {path}. "
                f"Train layer {layer} first."
            )

        state_dict = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(state_dict, strict=True)

    def _save_checkpoint(self, layer):
        path = self._checkpoint_path(layer)

        torch.save(self.model.state_dict(), path)

        print(f"Checkpoint saved: {path}")

    # --------------------------------------------------
    # Prepare a training stage
    # --------------------------------------------------

    def prepare_layer(self, layer):

        if layer not in (2, 3, 4):
            raise ValueError("Layer must be 2, 3, or 4.")

        if layer == 2:
            # Always start from the original pretrained model
            self.model = resnet18(
                weights=ResNet18_Weights.DEFAULT
            ).to(self.device)

        else:
            # Load the previous training stage
            self._load_checkpoint(layer - 1)

        # Freeze the entire backbone
        self._freeze_all()

        # Select the current residual layer
        target_layer = getattr(self.model, f"layer{layer}")

        if not self.train_full_layer:
            target_layer = target_layer[1].conv2

        # Unfreeze the selected layer
        for param in target_layer.parameters():
            param.requires_grad = True

        # Initialize a new classification head
        self._reset_fc()

        for param in self.model.fc.parameters():
            param.requires_grad = True

        self.current_layer = layer

        self.print_trainable_parameters()

        return self

    # --------------------------------------------------
    # Training
    # --------------------------------------------------

    def train_layer(
        self,
        layer,
        train_loader,
        val_loader=None,
        epochs=10,
        lr=1e-4,
        weight_decay=1e-4,
        criterion=None
    ):

        self.prepare_layer(layer)

        if criterion is None:
            criterion = nn.CrossEntropyLoss()

        criterion = criterion.to(self.device)

        optimizer = torch.optim.AdamW(
            filter(
                lambda p: p.requires_grad,
                self.model.parameters()
            ),
            lr=lr,
            weight_decay=weight_decay
        )

        history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": []
        }

        best_score = float("-inf")

        print(f"\nTraining layer {layer}")
        print("=" * 60)

        for epoch in range(epochs):

            self.train()

            # Prevent frozen BatchNorm statistics from changing
            self._freeze_batchnorm()

            running_loss = 0.0
            correct = 0
            total = 0

            for images, labels in train_loader:

                images = images.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad(set_to_none=True)

                outputs = self(images)

                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                running_loss += loss.item() * labels.size(0)

                predictions = outputs.argmax(dim=1)

                correct += (predictions == labels).sum().item()
                total += labels.size(0)

            train_loss = running_loss / total
            train_acc = correct / total

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)

            message = (
                f"Layer {layer} | "
                f"Epoch {epoch + 1:03d}/{epochs:03d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.2%}"
            )

            if val_loader is not None:

                val_loss, val_acc = self.evaluate(
                    val_loader,
                    criterion
                )

                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)

                message += (
                    f" | Val Loss: {val_loss:.4f}"
                    f" | Val Acc: {val_acc:.2%}"
                )

                score = val_acc

            else:
                score = -train_loss

            print(message)

            # Save the best model for this stage
            if score > best_score:

                best_score = score

                self._save_checkpoint(layer)

        # Restore the best weights instead of the last epoch
        self._load_checkpoint(layer)

        self.eval()

        return history

    # --------------------------------------------------
    # Individual training methods
    # --------------------------------------------------

    def train_layer2(self, train_loader, val_loader=None, **kwargs):

        return self.train_layer(
            layer=2,
            train_loader=train_loader,
            val_loader=val_loader,
            **kwargs
        )

    def train_layer3(self, train_loader, val_loader=None, **kwargs):

        return self.train_layer(
            layer=3,
            train_loader=train_loader,
            val_loader=val_loader,
            **kwargs
        )

    def train_layer4(self, train_loader, val_loader=None, **kwargs):

        return self.train_layer(
            layer=4,
            train_loader=train_loader,
            val_loader=val_loader,
            **kwargs
        )

    # --------------------------------------------------
    # Train all stages sequentially
    # --------------------------------------------------

    def train_all_layers(
        self,
        train_loader,
        val_loader=None,
        epochs=(10, 10, 10),
        learning_rates=(1e-4, 1e-4, 1e-4),
        **kwargs
    ):

        histories = {}

        for layer, num_epochs, lr in zip(
            (2, 3, 4),
            epochs,
            learning_rates
        ):

            histories[f"layer{layer}"] = self.train_layer(
                layer=layer,
                train_loader=train_loader,
                val_loader=val_loader,
                epochs=num_epochs,
                lr=lr,
                **kwargs
            )

        self.load_for_eval(layer=4)

        return histories

    # --------------------------------------------------
    # Load a trained model for inference
    # --------------------------------------------------

    def load_for_eval(self, layer=4):

        if layer not in (2, 3, 4):
            raise ValueError("Layer must be 2, 3, or 4.")

        self._load_checkpoint(layer)

        self._freeze_all()

        self.current_layer = layer

        self.to(self.device)
        self.eval()

        print(f"Layer {layer} checkpoint loaded for evaluation.")

        return self

    # --------------------------------------------------
    # Evaluate a dataset
    # --------------------------------------------------

    @torch.inference_mode()
    def evaluate(self, data_loader, criterion=None):

        self.eval()

        if criterion is None:
            criterion = nn.CrossEntropyLoss()

        criterion = criterion.to(self.device)

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in data_loader:

            images = images.to(self.device)
            labels = labels.to(self.device)

            outputs = self(images)

            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            running_loss += loss.item() * labels.size(0)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

        return running_loss / total, correct / total

    # --------------------------------------------------
    # Predict classes
    # --------------------------------------------------

    @torch.inference_mode()
    def predict(self, images, return_probabilities=False):

        self.eval()

        images = images.to(self.device)

        if images.ndim == 3:
            images = images.unsqueeze(0)

        logits = self(images)

        probabilities = torch.softmax(logits, dim=1)

        predictions = probabilities.argmax(dim=1)

        if return_probabilities:
            return predictions.cpu(), probabilities.cpu()

        return predictions.cpu()

    # --------------------------------------------------
    # Inspect trainable parameters
    # --------------------------------------------------

    def print_trainable_parameters(self):

        total = sum(
            p.numel()
            for p in self.model.parameters()
        )

        trainable = sum(
            p.numel()
            for p in self.model.parameters()
            if p.requires_grad
        )

        print("\nTrainable parameters:")

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                print(f"  {name}: {param.numel():,}")

        print(f"\nTotal:     {total:,}")
        print(f"Trainable: {trainable:,}")
        print(f"Frozen:    {total - trainable:,}")
        print(f"Ratio:     {100 * trainable / total:.2f}%")