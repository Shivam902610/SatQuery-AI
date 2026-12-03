
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "multilingual_intent_v2"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

queries = [
    "Tell me how much land was lost.",
    "कहाँ पर नए मकान बने हैं?",
    "ਕਿੰਨੇ ਖੇਤਰਾਂ ਵਿੱਚ ਤਬਦੀਲੀ ਆਈ ਹੈ?",
    "Compare the old and new satellite images.",
    "इन तस्वीरों में क्या खास बदलाव हुआ है?",
    "ਦੋਵਾਂ ਤਸਵੀਰਾਂ ਵਿੱਚ ਕੀ ਫਰਕ ਹੈ?",
    "Find the total affected area.",
    "नए निर्माण की जगह बताओ।",
    "ਜੰਗਲ ਕਿੰਨਾ ਘਟਿਆ ਹੈ?",
    "Analyze these images.",
    "दोनों सैटेलाइट तस्वीरों की तुलना करो और बताओ कि कहाँ बदलाव हुआ है।",
]

for query in queries:

    inputs = tokenizer(
        query,
        return_tensors="pt",
        truncation=True,
        max_length=64
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)
    confidence, prediction = torch.max(probabilities, dim=1)

    intent = model.config.id2label[prediction.item()]

    print("\nQuery:", query)
    print("Predicted intent:", intent)
    print(f"Confidence: {confidence.item():.4f}")
