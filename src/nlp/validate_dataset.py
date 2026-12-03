
import csv
import shutil
from collections import Counter
from pathlib import Path

path = Path("src/nlp/intent_dataset.csv")
backup = path.with_name("intent_dataset_backup.csv")

# Preserve the original dataset
shutil.copy2(path, backup)
print(f"Backup created: {backup}")

valid_intents = {
    "change_area",
    "change_location",
    "change_count",
    "change_comparison",
    "general_change"
}

valid_languages = {"english", "hindi", "punjabi"}

cleaned = []
seen_texts = set()

with open(path, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        text = (row.get("text") or "").strip()
        intent = (row.get("intent") or "").strip()
        language = (row.get("language") or "").strip()

        # Skip repeated CSV headers
        if text == "text" and intent == "intent" and language == "language":
            continue

        # Repair the three rows containing unquoted commas
        if None in row:
            extra = row[None]

            if (
                len(extra) == 1
                and intent.startswith(" ")
                and language == "general_change"
                and extra[0] in valid_languages
            ):
                text = f"{text},{intent.strip()}"
                intent = "general_change"
                language = extra[0]
            else:
                print("Skipped unrecognized malformed row:", row)
                continue

        # Validate labels
        if intent not in valid_intents or language not in valid_languages:
            print("Skipped invalid row:", row)
            continue

        if not text:
            continue

        # Remove duplicate texts
        key = text.casefold()

        if key in seen_texts:
            continue

        seen_texts.add(key)

        cleaned.append({
            "text": text,
            "intent": intent,
            "language": language
        })

# Save cleaned dataset
with open(path, "w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["text", "intent", "language"]
    )
    writer.writeheader()
    writer.writerows(cleaned)

print("\nDATASET REPAIR COMPLETE")
print("Total examples:", len(cleaned))

print("\nIntent distribution:")
for key, value in sorted(Counter(r["intent"] for r in cleaned).items()):
    print(key, ":", value)

print("\nLanguage distribution:")
for key, value in sorted(Counter(r["language"] for r in cleaned).items()):
    print(key, ":", value)

print("\nBackup available at:", backup)
