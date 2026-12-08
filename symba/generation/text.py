"""Text normalisation, duplicates and repeated sentence patterns."""

import re
import unicodedata
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

TOKEN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\w\s]")
WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")

FUNCTION_WORDS = frozenset("""
a an and as at before after by did do does during for from had has have he her
his in into is it its near not of on or she that the their there they this to
was were which with
""".split())


def normalise(text: str) -> str:
    """NFC form with single spaces."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def tokens(text: str) -> List[str]:
    """Words and punctuation marks."""
    return TOKEN.findall(normalise(text))


def words(text: str) -> List[str]:
    """Words in lower case."""
    return [word.lower() for word in WORD.findall(text)]


def char_ngrams(text: str, n: int = 3) -> Set[str]:
    """Set of character n-grams of a normalised lower-case text."""
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def jaccard(left: Set[str], right: Set[str]) -> float:
    """Size of the intersection over the size of the union."""
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def frame(text: str) -> str:
    """The text with every content word replaced by a placeholder."""
    return " ".join(word if word in FUNCTION_WORDS else "<content>"
                    for word in words(text))


def content_signature(text: str, n: int = 3) -> Tuple[str, ...]:
    """The ``n`` most frequent content words; ties in alphabetical order."""
    counts = Counter(word for word in words(text)
                     if word not in FUNCTION_WORDS and not word.isdigit())
    return tuple(sorted(counts, key=lambda word: (-counts[word], word))[:n])


class NoveltyCheck:
    """Compares a new example with all examples added before it."""

    def __init__(self, near_duplicate: float, max_same_frame: int,
                 max_same_content: int):
        self.near_duplicate = near_duplicate
        self.max_same_frame = max_same_frame
        self.max_same_content = max_same_content
        self._texts: Dict[str, List[Tuple[str, Set[str]]]] = {
            "premise": [], "clean": []}
        self._frames: Counter = Counter()
        self._contents: Counter = Counter()

    def add_texts(self, row: Dict) -> None:
        """Remember premise and clean hypothesis for the duplicate check."""
        for field, seen in self._texts.items():
            text = normalise(row[field]).lower()
            seen.append((text, char_ngrams(text)))

    def add(self, row: Dict) -> None:
        """Remember the texts and the sentence pattern of an example."""
        self.add_texts(row)
        frame_key, content_key = self._pattern(row)
        self._frames[frame_key] += 1
        self._contents[content_key] += 1

    def problem(self, row: Dict) -> Optional[str]:
        """Code of the first problem, or None when the example is new."""
        for field in self._texts:
            found = self._duplicate(field, row[field])
            if found:
                return found
        frame_key, content_key = self._pattern(row)
        if self._frames[frame_key] >= self.max_same_frame:
            return "diversity_premise_frame_cap"
        if self._contents[content_key] >= self.max_same_content:
            return "diversity_top_content_signature_cap"
        return None

    def _duplicate(self, field: str, text: str) -> Optional[str]:
        text = normalise(text).lower()
        grams = char_ngrams(text)
        for seen_text, seen_grams in self._texts[field]:
            if text == seen_text:
                return "duplicate_exact_text"
            if jaccard(grams, seen_grams) >= self.near_duplicate:
                return "duplicate_near_text"
        return None

    @staticmethod
    def _pattern(row: Dict) -> Tuple[Tuple, Tuple]:
        signature = content_signature(row["premise"] + " " + row["clean"])
        return ((row["operation"], row["domain"], frame(row["premise"])),
                (row["operation"], signature))
