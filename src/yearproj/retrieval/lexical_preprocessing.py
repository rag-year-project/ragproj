"""Симметричные, явно включаемые варианты токенизации лексического поиска."""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

_RUSSIAN = re.compile(r"[а-яё]+\Z")
_TOKEN = re.compile(r"[^\W_]+(?:[-./,′’'][^\W_]+)*", re.UNICODE)
_STOPS = frozenset("а в во и из к ко на о об от по с со у за до для как так мы вы он она они это привет здравствуйте добрый день спасибо подскажите пожалуйста".split())
_HOMOGLYPHS = str.maketrans("асекмортахву", "acekmoptaxby")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?\Z")
_UNITS = frozenset("мл кг мм см вт квт гц мин сек бар л °c единицав единицаа".split())


def is_technical(token: str) -> bool:
    """Выделить коды, числа и идентификаторы, которым нужна защита."""
    return any(char.isdigit() for char in token)


@dataclass(frozen=True)
class TextFeatures:
    """Параметры токенизации и морфологии для одной экспериментальной пары."""

    unicode_form: Literal["NFC", "NFD", "NFKC", "NFKD"] = "NFKC"
    fold_yo: bool = False
    technical: bool = False
    drop_stops: bool = False
    morphology: Callable[[str], str] | None = None
    ngrams: str = "words"

    def __call__(self, text: str) -> list[str]:
        """Преобразовать страницу или запрос, сохраняя отрицания и коды."""
        text = unicodedata.normalize(self.unicode_form, text)
        if self.technical:
            text = re.sub(r"(?<=\d)\s*(В|А)(?!\w)", r" единица\1", text)
        text = text.lower()
        if self.fold_yo:
            text = text.replace("ё", "е")
        words: list[str] = []
        chunks = _TOKEN.findall(text) if self.technical else re.findall(r"\w+", text)
        for chunk in chunks:
            if self.technical and is_technical(chunk):
                if _NUMBER.fullmatch(chunk):
                    words.append(chunk.replace(",", "."))
                else:
                    if re.search(r"[a-z]", chunk):
                        chunk = chunk.translate(_HOMOGLYPHS)
                    words.append("".join(char for char in chunk if char.isalnum()))
                continue
            if self.technical and re.fullmatch(r"[a-z]+['’′][a-z]+", chunk):
                words.append(re.sub("['’′]", "", chunk))
                continue
            for token in re.findall(r"\w+", chunk):
                if token in _UNITS:
                    words.append(token)
                    continue
                if self.drop_stops and token in _STOPS:
                    continue
                if self.morphology is not None and _RUSSIAN.fullmatch(token) and len(token) > 2:
                    token = self.morphology(token)
                words.append(token)
        if self.ngrams == "bigrams":
            words.extend(f"w:{first}~{second}" for first, second in zip(words[:], words[1:]))
        elif self.ngrams == "chars":
            words.extend(f"c:{word[i:i + 3]}" for word in words[:]
                         if word.isalpha() for i in range(len(word) - 2))
        return words


def query_factors(tokens: list[str]) -> dict[str, float]:
    """Применить общий вес 1,5 для кодов и чисел и 1,25 для биграмм."""
    return {token: 1.25 if token.startswith("w:") else 1.5
            for token in tokens if token.startswith("w:") or is_technical(token)}
