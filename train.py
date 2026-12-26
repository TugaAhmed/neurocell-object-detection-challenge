
import torch

from model import create_model
from data_prep import create_dataloaders, set_seed
from score import calculate_ap50
from configs import *


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# TRAINING EPOCH
# ==========================================

def train_one_epoch(model, loader, optimizer):

    model.train()

    total_loss = 0.0

    for images, targets in loader:

        images = [
            image.to(DEVICE)
            for image in images
        ]

        targets = [
            {
                key: value.to(DEVICE)
                for key, value in target.items()
            }
            for target in targets
        ]

        optimizer.zero_grad()

        loss_dict = model(images, targets)

        loss = sum(loss for loss in loss_dict.values())

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)

    return total_loss / len(loader.dataset)


# ==========================================
# VALIDATION
# ==========================================

@torch.no_grad()
def validate(model, loader):

    model.eval()

    predictions = []
    targets_list = []

    for images, targets in loader:

        images = [
            image.to(DEVICE)
            for image in images
        ]

        outputs = model(images)

        for output, target in zip(outputs, targets):

            predictions.append({
                "boxes": output["boxes"].cpu().numpy(),
                "scores": output["scores"].cpu().numpy(),
                "labels": output["labels"].cpu().numpy()
            })

            targets_list.append({
                "boxes": target["boxes"].cpu().numpy(),
                "labels": target["labels"].cpu().numpy()
            })

    ap50 = calculate_ap50(
        predictions,
        targets_list
    )

    return ap50


# ==========================================
# MAIN
# ==========================================

def main():

    set_seed()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")

    train_loader, val_loader = create_dataloaders()

    model = create_model(pretrained=True).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_ap50 = -1.0

    history = []

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer
        )

        val_ap50 = validate(
            model,
            val_loader
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Val AP@0.50: {val_ap50:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_ap50": val_ap50
        })

        if val_ap50 > best_ap50:

            best_ap50 = val_ap50

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_ap50": best_ap50,
                    "epoch": epoch + 1,
                    "seed": SEED
                },
                MODEL_DIR / "best_detector.pth"
            )

            print("Best model checkpoint saved.")

    print("\nTraining completed.")
    print(f"Best validation AP@0.50: {best_ap50:.4f}")

    # Save training history
    import json

    with open(MODEL_DIR / "history.json", "w") as file:
        json.dump(history, file, indent=4)


if __name__ == "__main__":
    main()
