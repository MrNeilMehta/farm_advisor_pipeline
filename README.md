# Farm advisory pipeline (multilingual, Gemini-backed)

A small retrieval-augmented pipeline for agronomy Q&A that answers in the
farmer's own language, with an automated faithfulness check to catch
translation drift, and an optional photo-assessment step for visible
crop/livestock symptoms.

Built as an exploration of ideas from AIFARMS / CropWizard (UIUC Center
for Digital Agriculture) around "virtual extension" access and trust in
AI agronomy advisory tools.

## How it works

1. **Retrieval** — the farmer's question (and optional photo assessment)
   is matched against a small knowledge base of extension-style snippets.
   In production this would be real embedding search over a document
   corpus rather than a fixed list.
2. **Generation** — the model answers using only the retrieved snippet,
   in the farmer's selected language.
3. **Faithfulness check** — a second call back-translates the answer to
   English and flags anything not supported by the retrieved source, so
   a reviewer who doesn't speak the target language can still verify it.
4. **Photo assessment** (optional) — a vision-model call describes
   visible symptoms in an uploaded photo as a lightweight stand-in for a
   specialized detector (e.g. a model fine-tuned on a crop-disease
   image dataset).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env and paste in your real GEMINI_API_KEY
```

Get a key at [Google AI Studio](https://aistudio.google.com/apikey).

## Run

```bash
python farm_advisory_pipeline_gemini.py
```

Or import and use directly:

```python
from farm_advisory_pipeline_gemini import ask

result = ask(
    question="My corn leaves are turning yellow starting at the tip, in a V-shape.",
    language="Spanish",
    image_path="corn_leaf.jpg",  # optional
)
print(result["answer"])
```

## Notes

- The knowledge base here is a small illustrative set, not
  SME-validated — a production version would source ground truth from
  Extension publications.
- Non-English output quality depends on the underlying model; a native
  speaker should review translations before any farmer-facing use.
