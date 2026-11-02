"""Mask personal data before it reaches the model provider or the traces, and put it back in the answer.

Regex detectors for what has a fixed shape: emails, card numbers (Luhn-checked), IBANs (mod-97-checked),
phone numbers. When in doubt it masks: a false positive costs a placeholder, a miss leaks data.
Names and addresses need an NER model (e.g. Microsoft Presidio); regexes cannot find them.
"""
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CARD = re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}\b")
PHONE = re.compile(r"(?<![\w-])\+?\(?\d[\d ().-]{7,}\d(?![\w-])")


def luhn_ok(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)][::-1]
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d > 4 else d * 2) for i, d in enumerate(digits))
    return total % 10 == 0


def iban_ok(value: str) -> bool:
    iban = value.replace(" ", "")
    rearranged = iban[4:] + iban[:4]
    return int("".join(str(int(ch, 36)) for ch in rearranged)) % 97 == 1


def phone_ok(value: str) -> bool:
    # 9–15 digits (E.164 max): skips "90 days", "TLS 1.2", "$199/month" and 16-digit card-like numbers
    return 9 <= len(re.sub(r"\D", "", value)) <= 15


DETECTORS = [  # order matters: a card number would also look like a phone number
    ("EMAIL", EMAIL, None),
    ("IBAN", IBAN, iban_ok),
    ("CARD", CARD, luhn_ok),
    ("PHONE", PHONE, phone_ok),
]


def mask(text: str) -> tuple[str, dict[str, str]]:
    """Replace personal data with placeholders like <EMAIL_1>; the same value always gets the same one."""
    mapping: dict[str, str] = {}
    by_value: dict[str, str] = {}
    for kind, pattern, valid in DETECTORS:
        def replace(match: re.Match, kind=kind, valid=valid) -> str:
            value = match.group(0)
            if valid and not valid(value):
                return value
            if value not in by_value:
                placeholder = f"<{kind}_{sum(k.startswith(f'<{kind}_') for k in mapping) + 1}>"
                by_value[value], mapping[placeholder] = placeholder, value
            return by_value[value]

        text = pattern.sub(replace, text)
    return text, mapping


def unmask(text: str, mapping: dict[str, str]) -> str:
    for placeholder, value in mapping.items():
        text = text.replace(placeholder, value)
    return text
