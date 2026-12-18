"""Display names and malignancy tags for both models' class labels. No torch import, so it's cheap to test."""

from __future__ import annotations

# HAM10000 codes map exactly.
MALIGNANCY = {
    "akiec": "pre-cancerous",
    "bcc":   "cancerous",
    "bkl":   "benign",
    "df":    "benign",
    "mel":   "cancerous",
    "nv":    "benign",
    "vasc":  "benign",
}

# Fitzpatrick17k uses free-text labels ("basal cell carcinoma", "psoriasis", ...).
# Flag the ones that are cancer or pre-cancer so the results-screen warning still fires.
# Everything else gets no tag rather than a guessed "benign".
_CANCER_WORDS = ("melanoma", "carcinoma", "lymphoma", "sarcoma", "malignant", "mycosis fungoides")
_PRECANCER_WORDS = ("actinic keratosis",)


def malignancy_for(code: str) -> str | None:
    if code in MALIGNANCY:
        return MALIGNANCY[code]
    label = code.lower()
    if any(w in label for w in _CANCER_WORDS):
        return "cancerous"
    if any(w in label for w in _PRECANCER_WORDS):
        return "pre-cancerous"
    return None


def display_name(code: str, full_names: dict[str, str] | None) -> str:
    if full_names and code in full_names:
        return full_names[code]
    return code[:1].upper() + code[1:]
