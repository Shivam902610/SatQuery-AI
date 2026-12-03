
import csv
import random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    f1_score
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "FacebookAI/xlm-roberta-base"

EPOCHS = 5
BATCH_SIZE = 4
LEARNING_RATE = 2e-5
MAX_LENGTH = 64
SEED = 42

VALID_INTENTS = [
    "change_area",
    "change_location",
    "change_count",
    "change_comparison",
    "general_change"
]

VALID_LANGUAGES = [
    "english",
    "hindi",
    "punjabi"
]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ==========================================
# PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = Path(__file__).resolve().parent / "intent_dataset.csv"

# New folder: preserve the previous checkpoint
OUTPUT_PATH = ROOT / "models" / "multilingual_intent_v2"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# ==========================================
# DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ==========================================
# LOAD DATASET
# ==========================================

texts = []
intents = []
languages = []

with open(DATA_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    required = {"text", "intent", "language"}

    if not required.issubset(reader.fieldnames or []):
        raise ValueError("Dataset must contain text, intent and language columns.")

    for row in reader:
        text = (row["text"] or "").strip()
        intent = (row["intent"] or "").strip()
        language = (row["language"] or "").strip()

        if not text:
            continue

        if intent not in VALID_INTENTS:
            raise ValueError(f"Invalid intent: {intent}")

        if language not in VALID_LANGUAGES:
            raise ValueError(f"Invalid language: {language}")

        texts.append(text)
        intents.append(intent)
        languages.append(language)

# ==========================================
# REMOVE DUPLICATES
# ==========================================

unique_data = {}

for text, intent, language in zip(texts, intents, languages):

    key = text.casefold()

    if key in unique_data:
        old_intent, old_language = unique_data[key]

        if old_intent != intent:
            raise ValueError(
                f"Conflicting labels for duplicate text: {text}"
            )

        continue

    unique_data[key] = (intent, language)

texts = list(unique_data.keys())
intents = [value[0] for value in unique_data.values()]
languages = [value[1] for value in unique_data.values()]

print("\nTotal examples:", len(texts))

print("\nIntent distribution:")
print(Counter(intents))

print("\nLanguage distribution:")
print(Counter(languages))

# ==========================================
# LABEL ENCODING
# ==========================================

labels_list = VALID_INTENTS

label2id = {
    label: index
    for index, label in enumerate(labels_list)
}

id2label = {
    index: label
    for label, index in label2id.items()
}

labels = np.array([
    label2id[intent]
    for intent in intents
])

# Stratify by both language and intent
strata = np.array([
    f"{intent}_{language}"
    for intent, language in zip(intents, languages)
])

indices = np.arange(len(texts))

# ==========================================
# TRAIN / VALIDATION / TEST SPLIT
# ==========================================

train_indices, temporary_indices = train_test_split(
    indices,
    test_size=0.30,
    random_state=SEED,
    stratify=strata
)

val_indices, test_indices = train_test_split(
    temporary_indices,
    test_size=0.50,
    random_state=SEED,
    stratify=strata[temporary_indices]
)

print("\nDataset split:")
print("Training:", len(train_indices))
print("Validation:", len(val_indices))
print("Testing:", len(test_indices))

# ==========================================
# TOKENIZER AND MODEL
# ==========================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading XLM-RoBERTa...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(labels_list),
    id2label=id2label,
    label2id=label2id
).to(device)

# ==========================================
# DATASET
# ==========================================

class IntentDataset(Dataset):

    def __init__(self, indices):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original_index = self.indices[index]

        return (
            texts[original_index],
            int(labels[original_index])
        )


def collate_batch(batch):

    batch_texts = [item[0] for item in batch]
    batch_labels = [item[1] for item in batch]

    encoded = tokenizer(
        batch_texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    encoded["labels"] = torch.tensor(
        batch_labels,
        dtype=torch.long
    )

    return encoded


train_dataset = IntentDataset(train_indices)
val_dataset = IntentDataset(val_indices)
test_dataset = IntentDataset(test_indices)

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_batch,
    generator=generator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_batch
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_batch
)

# ==========================================
# OPTIMIZER
# ==========================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_f1 = -1.0

# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate(loader):

    model.eval()

    predictions = []
    actual_labels = []

    with torch.no_grad():

        for batch in loader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]
            )

            preds = torch.argmax(
                outputs.logits,
                dim=1
            )

            predictions.extend(preds.cpu().tolist())

            actual_labels.extend(
                batch["labels"].cpu().tolist()
            )

    accuracy = accuracy_score(
        actual_labels,
        predictions
    )

    macro_f1 = f1_score(
        actual_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return accuracy, macro_f1, actual_labels, predictions


# ==========================================
# TRAINING
# ==========================================

print("\nStarting training...\n")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for batch in train_loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(**batch)

        loss = outputs.loss

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    val_accuracy, val_f1, _, _ = evaluate(val_loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {average_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f} | "
        f"Val Macro F1: {val_f1:.4f}"
    )

    # Save the best model using validation Macro F1
    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        model.save_pretrained(OUTPUT_PATH)
        tokenizer.save_pretrained(OUTPUT_PATH)

        print("Best model saved!")

# ==========================================
# LOAD BEST MODEL
# ==========================================

print("\nLoading best checkpoint...")

model = AutoModelForSequenceClassification.from_pretrained(
    OUTPUT_PATH
).to(device)

# ==========================================
# FINAL TEST EVALUATION
# ==========================================

test_accuracy, test_f1, y_true, y_pred = evaluate(test_loader)

print("\n========== FINAL TEST RESULTS ==========")

print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Macro F1: {test_f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels_list))),
        target_names=labels_list,
        zero_division=0
    )
)

# ==========================================
# LANGUAGE-WISE EVALUATION
# ==========================================

print("\n========== LANGUAGE-WISE RESULTS ==========")

test_languages = [
    languages[index]
    for index in test_indices
]

for language in VALID_LANGUAGES:

    selected = [
        i for i, lang in enumerate(test_languages)
        if lang == language
    ]

    language_true = [y_true[i] for i in selected]
    language_pred = [y_pred[i] for i in selected]

    accuracy = accuracy_score(
        language_true,
        language_pred
    )

    macro_f1 = f1_score(
        language_true,
        language_pred,
        average="macro",
        zero_division=0
    )

    print(
        f"{language.capitalize()} | "
        f"Samples: {len(selected)} | "
        f"Accuracy: {accuracy:.4f} | "
        f"Macro F1: {macro_f1:.4f}"
    )

print("\nTraining completed.")
print("Best validation Macro F1:", round(best_val_f1, 4))
print("Model saved at:", OUTPUT_PATH)
