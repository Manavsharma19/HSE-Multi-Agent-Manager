"""
Retrieval-augmented triage for HSE Multi-Agent Manager.

Before the triage model is called, the patient's symptoms are matched against
the reference notes in knowledge/*.md, and the closest sections are added to
the system prompt. Retrieval uses BM25 in plain Python, so it needs no extra
packages and no embedding service.

Each "## " heading in a knowledge file is one retrievable section.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has",
    "have", "i", "in", "is", "it", "its", "me", "my", "no", "not", "of", "on",
    "or", "out", "since", "so", "such", "than", "that", "the", "their", "there",
    "this", "to", "very", "was", "with", "without", "been", "had", "he", "she",
    "they", "we", "you", "your", "his", "her", "am", "do", "does", "did",
}


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens (accented letters kept, so Irish words survive),
    stopwords dropped and a light plural/suffix strip applied."""
    tokens = []
    for word in re.findall(r"[^\W\d_]+", text.lower()):
        if word in STOPWORDS or len(word) < 2:
            continue
        for suffix in ("ing", "es", "s"):
            if len(word) > len(suffix) + 3 and word.endswith(suffix):
                word = word[: -len(suffix)]
                break
        tokens.append(word)
    return tokens


@dataclass
class Section:
    source: str   # file name, e.g. "specialties.md"
    title: str    # the "## " heading
    text: str     # the body under the heading
    tokens: list[str]


def load_sections(directory: Path = KNOWLEDGE_DIR) -> list[Section]:
    sections = []
    for path in sorted(directory.glob("*.md")):
        title, body = None, []
        for line in path.read_text(encoding="utf-8").splitlines() + ["## "]:
            if line.startswith("## "):
                if title and "".join(body).strip():
                    text = " ".join(l.strip() for l in body if l.strip())
                    sections.append(Section(path.name, title, text, tokenize(title + " " + text)))
                title, body = line[3:].strip(), []
            elif title is not None:
                body.append(line)
    return sections


class BM25Retriever:
    def __init__(self, sections: list[Section], k1: float = 1.5, b: float = 0.75):
        self.sections = sections
        self.k1, self.b = k1, b
        self.tf = [Counter(s.tokens) for s in sections]
        self.avg_len = sum(len(s.tokens) for s in sections) / max(len(sections), 1)
        df = Counter(t for s in sections for t in set(s.tokens))
        n = len(sections)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def score(self, query_tokens: list[str], i: int) -> float:
        tf, length = self.tf[i], len(self.sections[i].tokens)
        total = 0.0
        for t in query_tokens:
            if t not in tf:
                continue
            f = tf[t]
            total += self.idf[t] * f * (self.k1 + 1) / (
                f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
        return total

    def search(self, query: str, k: int = 3, min_score: float = 0.5) -> list[tuple[Section, float]]:
        q = tokenize(query)
        if not q:
            return []
        scored = [(s, self.score(q, i)) for i, s in enumerate(self.sections)]
        scored = [(s, sc) for s, sc in scored if sc >= min_score]
        scored.sort(key=lambda x: x[1], reverse=True)
        if scored:  # drop weak matches far below the best one
            best = scored[0][1]
            scored = [(s, sc) for s, sc in scored if sc >= 0.4 * best]
        return scored[:k]


_retriever = None


def get_retriever() -> BM25Retriever:
    global _retriever
    if _retriever is None:
        _retriever = BM25Retriever(load_sections())
    return _retriever


def rag_enabled() -> bool:
    return os.getenv("RAG_ENABLED", "true").lower() not in ("0", "false", "no")


def build_context(symptoms: str, k: int = 3) -> tuple[str, list[str]]:
    """Return (context block for the prompt, list of section titles used)."""
    hits = get_retriever().search(symptoms, k=k)
    if not hits:
        return "", []
    lines = ["Reference notes retrieved for this patient (use them to support, not replace, your assessment):"]
    for section, _ in hits:
        lines.append(f"- [{section.title}] {section.text}")
    return "\n".join(lines), [s.title for s, _ in hits]
