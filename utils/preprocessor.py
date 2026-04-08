import re
import pandas as pd
from html.parser import HTMLParser


class HTMLTextExtractor(HTMLParser):
    """Strips HTML tags and returns plain text."""
    def __init__(self):
        super().__init__()
        self.text_parts = []

    def handle_data(self, data):
        self.text_parts.append(data)

    def get_text(self):
        return " ".join(self.text_parts)


def strip_html(text: str) -> str:
    """Convert HTML email body to plain text."""
    if not isinstance(text, str):
        return ""
    extractor = HTMLTextExtractor()
    try:
        extractor.feed(text)
        return extractor.get_text()
    except Exception:
        return text


def decode_with_fallback(text) -> str:
    """
    Phi_decode: Multi-encoding resolution.
    Tries UTF-8, Latin-1, ISO-8859-1 in order.
    """
    if isinstance(text, str):
        return text
    if isinstance(text, bytes):
        for encoding in ["utf-8", "latin-1", "iso-8859-1"]:
            try:
                return text.decode(encoding)
            except (UnicodeDecodeError, AttributeError):
                continue
    return str(text) if text is not None else ""


def extract_features(email: dict) -> dict:
    """
    Phi_structure: Select subject, sender, body from raw email.
    Returns cleaned feature dict.
    """
    return {
        "subject": decode_with_fallback(email.get("subject", "")),
        "sender":  decode_with_fallback(email.get("sender", "")),
        "body":    decode_with_fallback(email.get("body", ""))
    }


def normalize(email: dict) -> dict:
    """
    Phi_normalize: Unicode normalization, header stripping,
    whitespace compaction, lowercase.
    """
    import unicodedata

    def clean(text: str) -> str:
        text = strip_html(text)
        # Remove non-ASCII characters
        text = unicodedata.normalize("NFC", text)
        text = re.sub(r"[^\x00-\x7F]+", " ", text)
        # Strip quoted reply lines (lines starting with >)
        text = re.sub(r"^>.*$", "", text, flags=re.MULTILINE)
        # Remove email headers embedded in body
        text = re.sub(r"^(From|To|Cc|Date|Subject):.*$", "",
                      text, flags=re.MULTILINE | re.IGNORECASE)
        # Remove tracking pixels and artifacts
        text = re.sub(r"http\S+\.(png|jpg|gif|jpeg|svg|webp)\S*",
                      "", text, flags=re.IGNORECASE)
        # Compact whitespace
        text = re.sub(r"\s+", " ", text).strip()
        # Lowercase
        text = text.lower()
        return text

    return {
        "subject": clean(email["subject"]),
        "sender":  email["sender"].lower().strip(),
        "body":    clean(email["body"])
    }


def validate(email: dict) -> bool:
    """
    Phi_validate: Check sender contains '@' and body is non-empty.
    E_valid = { x | @ in x }
    """
    has_at = "@" in email.get("sender", "")
    has_body = len(email.get("body", "").strip()) > 0
    return has_at and has_body


def preprocess_email(raw_email: dict) -> dict | None:
    """
    Full preprocessing pipeline for a single email.
    Returns cleaned email dict or None if invalid.
    """
    email = extract_features(raw_email)
    email = normalize(email)
    if not validate(email):
        return None
    return email


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply full preprocessing pipeline to entire dataset.
    Expects columns: subject, sender, body, label
    Returns cleaned DataFrame with invalid rows dropped.
    """
    print(f"Preprocessing {len(df)} emails...")
    cleaned_rows = []

    for _, row in df.iterrows():
        raw = {
            "subject": row.get("subject", ""),
            "sender":  row.get("sender", ""),
            "body":    row.get("body", "")
        }
        cleaned = preprocess_email(raw)
        if cleaned is not None:
            cleaned["label"] = row.get("label", -1)
            cleaned_rows.append(cleaned)

    result = pd.DataFrame(cleaned_rows)
    dropped = len(df) - len(result)
    print(f"  Done. {len(result)} valid emails, {dropped} dropped.")
    return result.reset_index(drop=True)