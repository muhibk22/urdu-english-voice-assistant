"""Frozen normalization v1: preserve Urdu letters; CER includes spaces."""
import unicodedata

VERSION = "nfc-ascii-lower-punctuation-space-yeh-kaf-digits-v1"
MAPPING = str.maketrans("يك٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "یک01234567890123456789")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(MAPPING)
    text = "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in text)
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(text.split())
