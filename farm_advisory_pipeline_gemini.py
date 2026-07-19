"""
Voice/photo-in, multilingual-out farm advisory pipeline (Gemini version).

Real, runnable implementation of what the front-end demo simulates:
retrieval -> generation in the farmer's language -> back-translation
faithfulness check, with an optional photo assessed by a vision model
as a stand-in for a specialized detector (e.g. a YOLO-style model
fine-tuned on a crop-disease dataset).

Requires: pip install google-genai --break-system-packages
Set GEMINI_API_KEY in your environment before running.
"""

import json
import os

from google import genai
from google.genai import types

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv is optional; you can also just export GEMINI_API_KEY in your shell

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
# gemini-2.5-flash was deprecated for new API keys in 2026 — gemini-3.5-flash
# is the current default. If you want a cheaper/faster workhorse model
# instead, "gemini-3.1-flash-lite" is also available.
MODEL = "gemini-3.5-flash"

# In production this is a real vector database (embeddings + similarity
# search) built over CropWizard's extension document corpus. Here it's
# a small fixed list standing in for that index.
KNOWLEDGE_BASE = [
    {
        "id": "K1",
        "topic": "nitrogen deficiency in corn",
        "text": (
            "V-shaped yellowing beginning at the leaf tip and moving down the "
            "midrib on older, lower corn leaves is the classic symptom of "
            "nitrogen deficiency, since nitrogen is mobile and remobilized "
            "from older tissue to new growth. Confirm with a soil or tissue "
            "test. Supplemental sidedress nitrogen (UAN or urea) is generally "
            "still economical through about V8-V10; later rescue applications "
            "have weaker payback."
        ),
    },
    {
        "id": "K2",
        "topic": "rootworm resistance in corn-on-corn",
        "text": (
            "Rootworm feeding damage on a Bt rootworm hybrid after several "
            "consecutive years of corn-on-corn is a known sign of resistance "
            "developing under continuous selection pressure. Primary "
            "recommendation: rotate to a non-host crop such as soybeans for "
            "at least one season. If staying in corn, switch to a different "
            "Bt pyramid/mode of action and consider a supplemental "
            "soil-applied insecticide."
        ),
    },
    {
        "id": "K3",
        "topic": "cold soil corn planting risk",
        "text": (
            "Corn germination is poor below 50F soil temperature. Planting "
            "into cold soil ahead of a rain event raises the risk of "
            "imbibitional chilling injury in the first 24-48 hours, causing "
            "uneven or poor stands. Wait until soil temperature reaches and "
            "holds at 50F or above on a warming trend."
        ),
    },
    {
        "id": "K4",
        "topic": "soybean fungicide timing",
        "text": (
            "Small circular brown lesions with a yellow halo under humid "
            "conditions are consistent with Septoria brown spot or frogeye "
            "leaf spot in soybeans. A fungicide application is generally "
            "only justified when disease is present on upper leaves at or "
            "after R3 (early pod stage) under continued warm, humid "
            "conditions. Confirm diagnosis before applying."
        ),
    },
    {
        "id": "K5",
        "topic": "marestail herbicide resistance",
        "text": (
            "Repeated marestail (horseweed) escapes from burndown strongly "
            "suggest glyphosate- and/or ALS-resistant biotypes. Add a "
            "burndown or residual herbicide with a different site of action "
            "(for example 2,4-D or dicamba plus a Group 14 residual such as "
            "saflufenacil), applied before marestail bolts, and layer a "
            "residual product at planting."
        ),
    },
    {
        "id": "K6",
        "topic": "variable-rate irrigation on mixed soils",
        "text": (
            "Uneven watering across a pivot-irrigated field with mixed soil "
            "texture is a soil water-holding capacity mismatch. Recommend "
            "delineating management zones from soil/EC mapping and using "
            "variable-rate irrigation (VRI) to set different application "
            "depths per zone."
        ),
    },
]


def call_gemini(contents, max_output_tokens=400):
    response = client.models.generate_content(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            max_output_tokens=max_output_tokens,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        ),
    )
    return (response.text or "").strip()


def extract_json(text):
    cleaned = text.replace("```json", "").replace("```", "").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    return json.loads(cleaned[start : end + 1])


def assess_photo(image_path, question):
    """Vision-model stand-in for a specialized crop-disease detector."""
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    media_type = "image/jpeg" if image_path.lower().endswith((".jpg", ".jpeg")) else "image/png"

    contents = [
        f'A farmer submitted this photo with the description: "{question}". '
        "Describe in 2-3 sentences what visible symptoms, damage, or condition "
        "you can observe that would matter for crop/livestock advisory purposes. "
        "Be specific and factual, and note if the image is unclear rather than guessing.",
        types.Part.from_bytes(data=image_bytes, mime_type=media_type),
    ]
    return call_gemini(contents, max_output_tokens=500)


def select_snippet(question, visual_note=""):
    prompt = (
        f'A farmer asked (translate mentally first if not in English): "{question}"'
        f"{visual_note}\n\n"
        "Here is a knowledge base of extension snippets:\n\n"
        + "\n\n".join(f"{k['id']} ({k['topic']}): {k['text']}" for k in KNOWLEDGE_BASE)
        + '\n\nWhich single snippet ID is most relevant? Respond with ONLY a JSON '
        'object: {"selected_id": "<id>"}'
    )
    raw = call_gemini(prompt, max_output_tokens=300)
    try:
        selected_id = extract_json(raw)["selected_id"]
    except (json.JSONDecodeError, KeyError, ValueError):
        selected_id = KNOWLEDGE_BASE[0]["id"]
    return next((k for k in KNOWLEDGE_BASE if k["id"] == selected_id), KNOWLEDGE_BASE[0])


def generate_answer(question, snippet, language, visual_note=""):
    prompt = (
        "You are a farm advisory assistant. Answer the farmer's question using "
        "ONLY the information in the retrieved snippet below (and the visual "
        "assessment, if present, as supporting observation). Respond entirely "
        f"in {language}, in a direct, practical, spoken tone (this will be read aloud).\n\n"
        f"RETRIEVED SNIPPET: {snippet['text']}{visual_note}\n\n"
        f"FARMER'S QUESTION: {question}"
    )
    return call_gemini(prompt, max_output_tokens=800)


def check_faithfulness(snippet, answer, language):
    if language == "English":
        return {"faithful": True, "back_translation": answer, "issue": ""}
    prompt = (
        f"Retrieved snippet (English, ground truth): {snippet['text']}\n\n"
        f"Answer to audit (in {language}): {answer}\n\n"
        "Translate the answer back to English internally, then check whether it "
        "asserts anything not supported by the retrieved snippet. Respond with "
        'ONLY a JSON object: {"back_translation": "<English back-translation>", '
        '"faithful": <bool>, "issue": "<one sentence or empty string>"}'
    )
    raw = call_gemini(prompt, max_output_tokens=800)
    try:
        return extract_json(raw)
    except (json.JSONDecodeError, ValueError):
        return {"back_translation": "(could not parse)", "faithful": False, "issue": "Audit response could not be parsed."}


def ask(question, language="Spanish", image_path=None):
    """Run the full pipeline for one question and return a result dict."""
    visual_note = ""
    visual_assessment = None
    if image_path:
        visual_assessment = assess_photo(image_path, question)
        visual_note = f"\n\nVisual assessment from an attached photo: {visual_assessment}"

    snippet = select_snippet(question, visual_note)
    answer = generate_answer(question, snippet, language, visual_note)
    check = check_faithfulness(snippet, answer, language)

    return {
        "question": question,
        "visual_assessment": visual_assessment,
        "retrieved_snippet_id": snippet["id"],
        "retrieved_snippet": snippet["text"],
        "language": language,
        "answer": answer,
        "faithful": check.get("faithful"),
        "back_translation": check.get("back_translation"),
        "issue": check.get("issue"),
    }


if __name__ == "__main__":
    result = ask(
        question="My corn leaves are turning yellow starting at the tip, in a V-shape.",
        language="Spanish",
        # image_path="corn_leaf.jpg",  # uncomment to test the photo path
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
