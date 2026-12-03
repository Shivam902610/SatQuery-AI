
import torch
from torch.utils.data import DataLoader

from levir_dataset import LEVIRDataset
from siamese_resnet34_unet import SiameseResNet34UNet


# ---------------- CONFIGURATION ----------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = "data/LEVIR-CD/raw"

CHECKPOINT_PATH = (
    "models/siamese_resnet34_unet_partial_best.pth"
)

BATCH_SIZE = 2

THRESHOLDS = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70
]


# ---------------- DATASET ----------------

val_dataset = LEVIRDataset(
    root=DATA_ROOT,
    split="val",
    image_size=256,
    augment=False,
    normalize=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print(f"Validation images: {len(val_dataset)}")
print(f"Device: {DEVICE}")


# ---------------- LOAD MODEL ----------------

model = SiameseResNet34UNet(
    pretrained=False,
    trainable_layers=("layer3", "layer4")
).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint)

model.eval()

print("Partial fine-tuned model loaded successfully.")


# ---------------- COLLECT PREDICTIONS ----------------

all_probabilities = []
all_masks = []

with torch.no_grad():

    for image_a, image_b, mask in val_loader:

        image_a = image_a.to(DEVICE)
        image_b = image_b.to(DEVICE)

        outputs = model(image_a, image_b)

        probabilities = torch.sigmoid(outputs)

        all_probabilities.append(
            probabilities.cpu()
        )

        all_masks.append(mask.cpu())

all_probabilities = torch.cat(
    all_probabilities, dim=0
)

all_masks = torch.cat(
    all_masks, dim=0
)

print("Validation predictions collected.")


# ---------------- METRIC CALCULATION ----------------

def calculate_metrics(probabilities, masks, threshold):

    predictions = (probabilities >= threshold).float()

    tp = (predictions * masks).sum().item()

    fp = (
        predictions * (1 - masks)
    ).sum().item()

    fn = (
        (1 - predictions) * masks
    ).sum().item()

    tn = (
        (1 - predictions) * (1 - masks)
    ).sum().item()

    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)

    f1 = (
        2 * precision * recall
        / (precision + recall + 1e-7)
    )

    iou = tp / (tp + fp + fn + 1e-7)

    accuracy = (
        (tp + tn) / (tp + tn + fp + fn + 1e-7)
    )

    return precision, recall, f1, iou, accuracy


# ---------------- THRESHOLD EVALUATION ----------------

best_f1 = 0.0
best_threshold = 0.0

print("\nValidation Results:\n")

for threshold in THRESHOLDS:

    precision, recall, f1, iou, accuracy = (
        calculate_metrics(
            all_probabilities,
            all_masks,
            threshold
        )
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f} | "
        f"IoU: {iou:.4f} | "
        f"Accuracy: {accuracy:.4f}"
    )

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold


# ---------------- FINAL RESULT ----------------

print("\nBest validation threshold:", best_threshold)
print(f"Best validation F1: {best_f1:.4f}")
