"""Tests for the retrieval step. Run from Backend/: python -m pytest tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import build_context, get_retriever, load_sections, tokenize


def top_title(query):
    hits = get_retriever().search(query, k=1)
    return hits[0][0].title if hits else None


def test_sections_load():
    titles = {s.title for s in load_sections()}
    assert "Cardiology" in titles and "General" in titles
    assert any(t.startswith("Level 1") for t in titles)


def test_tokenize_keeps_accents_and_drops_stopwords():
    assert tokenize("The pain in my chest") == ["pain", "chest"]
    assert "ginearálta" in tokenize("Ginearálta")


def test_chest_pain_finds_cardiology():
    assert top_title("crushing chest pain spreading to my left arm") == "Cardiology"


def test_stroke_signs_find_neurology():
    assert top_title("face drooping on one side and slurred speech") == "Neurology"


def test_pregnancy_bleeding_finds_maternity():
    assert top_title("I am pregnant and there is bleeding with contractions") == "Maternity"


def test_eye_chemical_finds_ophthalmology():
    assert top_title("got a chemical in my eye, vision blurred") == "Ophthalmology"


def test_unrelated_text_retrieves_nothing():
    assert get_retriever().search("qwerty zxcvb") == []
    assert build_context("") == ("", [])


def test_context_lists_sources():
    context, sources = build_context("chest pain and palpitations")
    assert sources and sources[0] == "Cardiology"
    assert context.startswith("Reference notes")
