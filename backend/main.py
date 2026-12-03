
import sys
import io
import base64
from pathlib import Path

import torch
import numpy as np
import httpx

from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from scipy import ndimage


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src" / "vision")
)

from siamese_unet import SiameseUNet
from building_detector import predict_buildings


# ==========================================
# CONFIGURATION
# ==========================================

app = FastAPI(title="SatQuery AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PATCH_SIZE = 512
THRESHOLD = 0.10

VISION_MODEL_PATH = (
    PROJECT_ROOT / "models" / "siamese_unet_patch_best.pth"
)

INTENT_MODEL_PATH = (
    PROJECT_ROOT / "models" / "multilingual_intent_v2"
)

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:3b"

print("SatQuery AI device:", DEVICE)


# ==========================================
# LOAD SIAMESE U-NET
# ==========================================

if not VISION_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Vision model not found: {VISION_MODEL_PATH}"
    )

vision_model = SiameseUNet().to(DEVICE)

vision_model.load_state_dict(
    torch.load(
        VISION_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

vision_model.eval()

print("Siamese U-Net loaded successfully.")


# ==========================================
# LOAD XLM-R
# ==========================================

if not INTENT_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Intent model not found: {INTENT_MODEL_PATH}"
    )

tokenizer = AutoTokenizer.from_pretrained(
    INTENT_MODEL_PATH
)

intent_model = AutoModelForSequenceClassification.from_pretrained(
    INTENT_MODEL_PATH
).to(DEVICE)

intent_model.eval()

print("XLM-R loaded successfully.")
print("Building detection model loaded through building_detector.")


# ==========================================
# INTENT UNDERSTANDING
# ==========================================

INTENT_DESCRIPTIONS = {
    "change_area": "Estimate the area affected by detected changes.",
    "change_location": "Identify locations of detected changes.",
    "change_count": "Estimate separate change regions.",
    "change_comparison": "Compare changes between both images.",
    "general_change": "Summarize detected geographical changes."
}


def understand_query(query: str):

    inputs = tokenizer(
        query,
        return_tensors="pt",
        truncation=True,
        max_length=64
    ).to(DEVICE)

    with torch.no_grad():

        outputs = intent_model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    intent = intent_model.config.id2label[
        prediction.item()
    ]

    return {
        "intent": intent,
        "description": INTENT_DESCRIPTIONS.get(
            intent,
            "Analyze satellite image changes."
        ),
        "confidence": round(confidence.item(), 4)
    }


# ==========================================
# IMAGE CHANGE PREDICTION
# ==========================================

def predict(image_a, image_b):

    height, width, _ = image_a.shape

    if image_a.shape != image_b.shape:
        raise ValueError(
            "Both images must have identical dimensions."
        )

    padded_h = (
        (height + PATCH_SIZE - 1) // PATCH_SIZE
    ) * PATCH_SIZE

    padded_w = (
        (width + PATCH_SIZE - 1) // PATCH_SIZE
    ) * PATCH_SIZE

    a_pad = np.zeros(
        (padded_h, padded_w, 3),
        dtype=np.float32
    )

    b_pad = np.zeros_like(a_pad)

    a_pad[:height, :width] = image_a
    b_pad[:height, :width] = image_b

    result = np.zeros(
        (padded_h, padded_w),
        dtype=np.uint8
    )

    with torch.no_grad():

        for top in range(0, padded_h, PATCH_SIZE):

            for left in range(0, padded_w, PATCH_SIZE):

                a = a_pad[
                    top:top + PATCH_SIZE,
                    left:left + PATCH_SIZE
                ]

                b = b_pad[
                    top:top + PATCH_SIZE,
                    left:left + PATCH_SIZE
                ]

                a = (
                    torch.from_numpy(a.copy())
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(DEVICE)
                )

                b = (
                    torch.from_numpy(b.copy())
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(DEVICE)
                )

                probabilities = torch.sigmoid(
                    vision_model(a, b)
                )

                mask = (
                    probabilities >= THRESHOLD
                ).squeeze().cpu().numpy()

                result[
                    top:top + PATCH_SIZE,
                    left:left + PATCH_SIZE
                ] = mask.astype(np.uint8) * 255

    return result[:height, :width]


# ==========================================
# IMAGE TO BASE64
# ==========================================

def image_to_base64(image):

    buffer = io.BytesIO()

    Image.fromarray(image).save(
        buffer,
        format="PNG"
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


# ==========================================
# QWEN NATURAL LANGUAGE ANSWERING
# ==========================================

async def generate_answer(query, intent, statistics):

    prompt = f"""
You are SatQuery AI, a satellite image change analysis assistant.

The user asked:
{query}

The detected image-analysis results are:
{statistics}

Detected intent: {intent}

IMPORTANT RULES:

1. Answer the user's actual question, not just the intent label.
2. Use only the supplied analysis results.
3. Never invent buildings, roads, objects, locations or visual details.
4. The region_count represents connected change regions.
   It does NOT represent the number of buildings.
5. Do not claim an exact building count because this system
   has not performed building detection in this analysis.
6. changed_pixels represents pixels classified as changed.
7. change_percentage represents the percentage of image pixels
   classified as changed.
8. If the user asks something unrelated to satellite imagery,
   politely explain that you specialize in satellite image analysis.
9. If the supplied data cannot answer a question, say so clearly.
10. Respond in the same language as the user's question.
11. Keep the answer clear, concise and factual.

Generate the answer now.
"""

    async with httpx.AsyncClient(timeout=90.0) as client:

        response = await client.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a factual multilingual "
                            "satellite image analysis assistant."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "stream": False,
                "options": {
                    "temperature": 0.2
                }
            }
        )

        response.raise_for_status()

        data = response.json()

        return data["message"]["content"].strip()


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/")
def home():

    return {
        "message": "SatQuery AI backend is running",
        "status": "online",
        "device": str(DEVICE),
        "vision_model": "Siamese U-Net",
        "building_model": "U-Net++ EfficientNet-B4",
        "intent_model": "XLM-RoBERTa",
        "language_model": OLLAMA_MODEL,
        "supported_languages": [
            "English",
            "Hindi",
            "Punjabi"
        ]
    }


# ==========================================
# SATELLITE IMAGE CHANGE ANALYSIS
# ==========================================

@app.post("/analyze")
async def analyze(
    image_a: UploadFile = File(...),
    image_b: UploadFile = File(...),
    query: str = Form(...)
):

    try:

        # Validate uploads
        if (
            not image_a.content_type
            or not image_a.content_type.startswith("image/")
        ):
            raise ValueError("First upload must be an image.")

        if (
            not image_b.content_type
            or not image_b.content_type.startswith("image/")
        ):
            raise ValueError("Second upload must be an image.")

        if not query.strip():
            raise ValueError("Please enter a question.")

        # Understand query
        query_result = understand_query(query)

        # Read images
        a = np.array(
            Image.open(
                io.BytesIO(await image_a.read())
            ).convert("RGB"),
            dtype=np.float32
        ) / 255.0

        b = np.array(
            Image.open(
                io.BytesIO(await image_b.read())
            ).convert("RGB"),
            dtype=np.float32
        ) / 255.0

        # Predict changes
        change_map = predict(a, b)

        # Generate overlay
        overlay = (
            b * 255
        ).astype(np.uint8).copy()

        changed = change_map > 0

        overlay[changed] = (
            0.5 * overlay[changed]
            + 0.5 * np.array([255, 0, 0])
        ).astype(np.uint8)

        # Calculate statistics
        changed_pixels = int(
            np.count_nonzero(changed)
        )

        total_pixels = int(change_map.size)

        change_percentage = round(
            (changed_pixels / total_pixels) * 100,
            2
        )

        # Count connected change regions
        binary_mask = (
            change_map > 0
        ).astype(np.uint8)

        _, region_count = ndimage.label(
            binary_mask
        )

        region_count = int(region_count)

        # Prepare grounded statistics
        statistics = {
            "image_width": int(a.shape[1]),
            "image_height": int(a.shape[0]),
            "changed_pixels": changed_pixels,
            "total_pixels": total_pixels,
            "change_percentage": change_percentage,
            "detected_change_regions": region_count
        }

        # Generate Qwen answer
        try:

            summary = await generate_answer(
                query,
                query_result["intent"],
                statistics
            )

            llm_status = "success"

        except Exception as llm_error:

            print("Ollama error:", str(llm_error))

            summary = (
                f"Detected changes cover {change_percentage}% "
                f"of the image across approximately "
                f"{region_count} separate change regions. "
                "Natural language generation is currently unavailable."
            )

            llm_status = "unavailable"

        # Return results
        return {
            "success": True,
            "query": query,
            "intent": query_result["intent"],
            "intent_confidence": query_result["confidence"],
            "query_description": query_result["description"],
            "width": int(a.shape[1]),
            "height": int(a.shape[0]),
            "changed_pixels": changed_pixels,
            "total_pixels": total_pixels,
            "change_percentage": change_percentage,
            "region_count": region_count,
            "summary": summary,
            "llm_status": llm_status,
            "change_map": image_to_base64(change_map),
            "overlay": image_to_base64(overlay)
        }

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )


# ==========================================
# BUILDING DETECTION API
# ==========================================

@app.post("/detect-buildings")
async def detect_buildings(
    image: UploadFile = File(...)
):

    try:

        # Validate uploaded image
        if (
            not image.content_type
            or not image.content_type.startswith("image/")
        ):
            raise ValueError("Please upload a valid image.")

        image_bytes = await image.read()

        if not image_bytes:
            raise ValueError("Uploaded image is empty.")

        # Read image
        satellite_image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        # Run building detection
        result = predict_buildings(satellite_image)

        building_mask = result["mask"]

        # Create overlay
        original = np.array(
            satellite_image
        ).copy()

        overlay = original.copy()

        building_pixels = building_mask > 0

        overlay[building_pixels] = (
            original[building_pixels] * 0.4
            + np.array([255, 0, 0]) * 0.6
        ).astype(np.uint8)

        # Return results
        return {
            "success": True,
            "model": "U-Net++ EfficientNet-B4",
            "estimated_building_count": result[
                "estimated_building_count"
            ],
            "building_pixels": result["building_pixels"],
            "building_percentage": result[
                "building_percentage"
            ],
            "width": result["image_width"],
            "height": result["image_height"],
            "mask": image_to_base64(building_mask),
            "overlay": image_to_base64(overlay),
            "count_note": (
                "Count represents connected predicted regions, "
                "not guaranteed individual buildings."
            )
        }

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

# ==========================================
# BUILDING CHANGE DETECTION API
# ==========================================

MIN_CHANGE_AREA = 20


def filter_change_regions(mask):
    """Remove very small connected regions from a binary mask."""

    labels, count = ndimage.label(mask)

    if count == 0:
        return np.zeros_like(mask, dtype=np.uint8), 0

    sizes = np.bincount(labels.ravel())

    valid_labels = np.where(
        sizes >= MIN_CHANGE_AREA
    )[0]

    valid_labels = valid_labels[valid_labels != 0]

    filtered = np.isin(labels, valid_labels).astype(np.uint8)

    return filtered, len(valid_labels)


@app.post("/building-change-detection")
async def building_change_detection(
    image_before: UploadFile = File(...),
    image_after: UploadFile = File(...)
):
    try:
        # Validate uploaded files
        for uploaded in [image_before, image_after]:
            if (
                not uploaded.content_type
                or not uploaded.content_type.startswith("image/")
            ):
                raise ValueError("Both uploads must be valid images.")

        before_bytes = await image_before.read()
        after_bytes = await image_after.read()

        if not before_bytes or not after_bytes:
            raise ValueError("Both satellite images are required.")

        # Read images
        before_image = Image.open(
            io.BytesIO(before_bytes)
        ).convert("RGB")

        after_image = Image.open(
            io.BytesIO(after_bytes)
        ).convert("RGB")

        # Check dimensions
        if before_image.size != after_image.size:
            raise ValueError(
                "Both images must have identical dimensions. "
                "Please align and resize them before uploading."
            )

        width, height = before_image.size

        # Run the existing building detector on both dates
        before_result = predict_buildings(before_image)
        after_result = predict_buildings(after_image)

        before_mask = (
            before_result["mask"] > 0
        ).astype(np.uint8)

        after_mask = (
            after_result["mask"] > 0
        ).astype(np.uint8)

        # Ensure masks have matching dimensions
        if before_mask.shape != after_mask.shape:
            raise ValueError(
                "Predicted masks have different dimensions."
            )

        # Detect candidate construction and demolition
        new_buildings = (
            (after_mask == 1) & (before_mask == 0)
        ).astype(np.uint8)

        demolished_buildings = (
            (before_mask == 1) & (after_mask == 0)
        ).astype(np.uint8)

        # Remove small noisy regions
        new_buildings, new_region_count = filter_change_regions(
            new_buildings
        )

        demolished_buildings, demolished_region_count = (
            filter_change_regions(demolished_buildings)
        )

        # Calculate pixel statistics
        new_pixels = int(new_buildings.sum())
        demolished_pixels = int(demolished_buildings.sum())

        total_pixels = width * height

        new_percentage = round(
            (new_pixels / total_pixels) * 100, 2
        )

        demolished_percentage = round(
            (demolished_pixels / total_pixels) * 100, 2
        )

        net_building_pixels = new_pixels - demolished_pixels

        # Create combined change map
        change_map = np.zeros(
            (height, width, 3),
            dtype=np.uint8
        )

        # Green = candidate new construction
        change_map[new_buildings == 1] = [0, 255, 0]

        # Red = candidate demolition
        change_map[demolished_buildings == 1] = [255, 0, 0]

        # Create overlay on later image
        overlay = np.array(after_image).copy()

        new_pixels_mask = new_buildings == 1
        demolished_pixels_mask = demolished_buildings == 1

        overlay[new_pixels_mask] = (
            0.5 * overlay[new_pixels_mask]
            + 0.5 * np.array([0, 255, 0])
        ).astype(np.uint8)

        overlay[demolished_pixels_mask] = (
            0.5 * overlay[demolished_pixels_mask]
            + 0.5 * np.array([255, 0, 0])
        ).astype(np.uint8)

        # Return results
        return {
            "success": True,
            "model": "U-Net++ EfficientNet-B4",
            "width": width,
            "height": height,

            "new_building_pixels": new_pixels,
            "demolished_building_pixels": demolished_pixels,

            "new_building_regions": new_region_count,
            "demolished_building_regions": demolished_region_count,

            "new_building_percentage": new_percentage,
            "demolished_building_percentage": demolished_percentage,

            "net_building_pixel_change": net_building_pixels,

            "before_building_pixels": int(before_mask.sum()),
            "after_building_pixels": int(after_mask.sum()),

            "before_mask": image_to_base64(
                before_mask * 255
            ),

            "after_mask": image_to_base64(
                after_mask * 255
            ),

            "new_buildings_mask": image_to_base64(
                new_buildings * 255
            ),

            "demolished_buildings_mask": image_to_base64(
                demolished_buildings * 255
            ),

            "change_map": image_to_base64(change_map),
            "overlay": image_to_base64(overlay),

            "interpretation_note": (
                "These are candidate building changes derived from "
                "independent segmentation masks. They are not verified "
                "construction or demolition events. Image alignment "
                "and segmentation errors can produce false changes. "
                "Connected regions are not guaranteed individual buildings."
            )
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
