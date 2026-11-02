"""Split markdown documents into overlapping chunks, keeping the nearest heading as context."""
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    source: str
    heading: str
    text: str


def chunk_markdown(source: str, markdown: str, max_chars: int = 800, overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    heading = ""
    for section in re.split(r"(?m)^(?=#{1,3} )", markdown):
        section = section.strip()
        if not section:
            continue
        first_line = section.splitlines()[0]
        if first_line.startswith("#"):
            heading = first_line.lstrip("#").strip()
        start = 0
        while start < len(section):
            end = min(start + max_chars, len(section))
            chunks.append(Chunk(source=source, heading=heading, text=section[start:end].strip()))
            if end == len(section):
                break
            start = end - overlap
    return chunks
