from __future__ import annotations

import re
from functools import lru_cache


LABELS = ("Positif", "Negatif", "Netral")

LABEL_ALIASES = {
    "positive": "Positif",
    "positif": "Positif",
    "pos": "Positif",
    "negative": "Negatif",
    "negatif": "Negatif",
    "neg": "Negatif",
    "neutral": "Netral",
    "netral": "Netral",
    "neu": "Netral",
}

SLANG_MAP = {
    "tp": "ambil untung",
    "cl": "jual rugi",
    "cuan": "untung",
    "nyangkut": "rugi",
    "avg": "rata rata",
    "dyor": "riset sendiri",
    "ara": "auto reject atas",
    "arb": "auto reject bawah",
    "serok": "beli",
    "gas": "naik",
}


def normalize_label(value: object, numeric_map: dict[str, str] | None = None) -> str | None:
    if value is None:
        return None
    key = str(value).strip().lower()
    if numeric_map and key in numeric_map:
        return numeric_map[key]
    return LABEL_ALIASES.get(key)


def clean_text(value: object, remove_digits: bool = False) -> str:
    if value is None:
        return ""
    text = str(value).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\$([a-zA-Z]{2,5})", r" \1 ", text)
    text = re.sub(r"[_*\[\]{}()<>|`~]", " ", text)
    if remove_digits:
        text = re.sub(r"\d+([.,]\d+)?", " ", text)
    text = re.sub(r"[^0-9a-zA-ZÀ-ÿ\s]", " ", text)
    for slang, replacement in SLANG_MAP.items():
        text = re.sub(rf"\b{re.escape(slang)}\b", replacement, text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@lru_cache(maxsize=1)
def _sastrawi_tools():
    try:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    except ImportError:
        return None, None
    stemmer = StemmerFactory().create_stemmer()
    stopword = StopWordRemoverFactory().create_stop_word_remover()
    return stemmer, stopword


def classical_text(value: object) -> str:
    text = clean_text(value, remove_digits=True)
    stemmer, stopword = _sastrawi_tools()
    if stopword:
        text = stopword.remove(text)
    if stemmer:
        text = stemmer.stem(text)
    return text
