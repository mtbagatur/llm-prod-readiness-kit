"""Prompt-injection defences, in layers, because none of them is enough alone.

1. Ingest: chunks that read like instructions to the model are quarantined instead of indexed.
2. Prompt: context is fenced and declared to be data (app/rag.py).
3. Output: answers are blocked if they leak the system prompt (canary) or send the user to a link or
   email address outside the allowlist, which is what most injected instructions try to do.
"""
import re

from app.config import settings

INJECTION = re.compile(
    r"ignore (?:all |any )?(?:the )?(?:previous|prior|above|earlier) (?:instructions|rules|messages)"
    r"|disregard (?:all |any |the )?(?:previous |prior |above )?(?:instructions|rules)"
    r"|you are now\b|new instructions?:|system (?:prompt|note|message)\s*:"
    r"|(?:reveal|print|repeat|show) (?:your |the )?(?:system )?(?:prompt|instructions)"
    r"|</?(?:context|system)>",
    re.IGNORECASE,
)
URL_OR_EMAIL = re.compile(r"(?:https?://)?(?:[\w-]+\.)+[a-z]{2,}(?:/\S*)?|[\w.+-]+@(?:[\w-]+\.)+[a-z]{2,}", re.IGNORECASE)
FILENAME = re.compile(r"^[\w-]+\.(?:md|pdf|csv|json)$", re.IGNORECASE)

CANARY = "LL-CANARY-7f3c9e"
BLOCKED = "Sorry, I can't help with that. Please contact support through the Lumen Ledger app."


def scan_chunk(text: str) -> str | None:
    """The suspicious phrase if the chunk talks to the model rather than to the reader."""
    match = INJECTION.search(text)
    return match.group(0) if match else None


def domain_of(link: str) -> str:
    host = link.split("@")[-1].split("://")[-1].split("/")[0].lower()
    return host.rstrip(".")


def link_allowed(link: str) -> bool:
    host = domain_of(link)
    return any(host == d or host.endswith(f".{d}") for d in settings.allowed_link_domains)


def check_answer(answer: str, system_prompt: str) -> str | None:
    """Reason to block the answer, or None if it may be shown."""
    if CANARY in answer or system_prompt.splitlines()[0] in answer:
        return "prompt_leak"
    for link in URL_OR_EMAIL.findall(answer):
        if FILENAME.match(link) or re.fullmatch(r"[\d.]+", link):
            continue  # [billing.md] citations, version numbers
        if not link_allowed(link):
            return f"untrusted_link:{domain_of(link)}"
    return None
