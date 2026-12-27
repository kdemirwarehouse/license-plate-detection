"""National plate grammars: normalising, validating and formatting plate text.

``valid`` is deliberately three-valued. ``None`` means "no grammar for this country",
which is different from "this breaks the country's rules".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Country names used by the OCR model, mapped to the code printed on the plate itself.
COUNTRY_CODES = {
    "Austria": "A",
    "Belgium": "B",
    "Bulgaria": "BG",
    "Croatia": "HR",
    "Czech Republic": "CZ",
    "Denmark": "DK",
    "Finland": "FIN",
    "France": "F",
    "Germany": "D",
    "Greece": "GR",
    "Hungary": "H",
    "Ireland": "IRL",
    "Italy": "I",
    "Netherlands": "NL",
    "Norway": "N",
    "Poland": "PL",
    "Portugal": "P",
    "Romania": "RO",
    "Spain": "E",
    "Sweden": "S",
    "Switzerland": "CH",
    "Turkey": "TR",
    "Ukraine": "UA",
    "United Kingdom": "UK",
    "United States": "USA",
}

_TO_DIGIT = str.maketrans({"O": "0", "D": "0", "Q": "0", "I": "1", "Z": "2", "S": "5", "B": "8"})
_TO_LETTER = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B"})

# Turkish plates: province 01-81, then letters without Q, W, X; fewer letters allow more digits.
# Two letters with only two digits is rare but real: 44 FT 79, 34 PG 77.
_TR = re.compile(
    r"^(0[1-9]|[1-7]\d|8[01])(?:([A-PR-VYZ])(\d{4,5})|([A-PR-VYZ]{2})(\d{2,4})|([A-PR-VYZ]{3})(\d{2,3}))$"
)
_TR_SHAPE = re.compile(r"^([0-9A-Z]{2})([0-9A-Z]{3,7})$")
_GRAMMARS = {
    "D": re.compile(r"^([A-ZÄÖÜ]{2,5})(\d{1,4}[EH]?)$"),
    "E": re.compile(r"^(\d{4})([BCDFGHJKLMNPRSTVWXYZ]{3})$"),
    "F": re.compile(r"^([A-HJ-NP-TV-Z]{2})(\d{3})([A-HJ-NP-TV-Z]{2})$"),
    "P": re.compile(r"^([A-Z]{2}|\d{2})([A-Z]{2}|\d{2})([A-Z]{2}|\d{2})$"),
    "PL": re.compile(r"^([A-Z]{2,3})(\d[0-9A-Z]{3,4})$"),
}
_SEPARATORS = {"F": "-"}


@dataclass(frozen=True, slots=True)
class FormattedPlate:
    text: str
    display: str
    valid: bool | None


def normalize(text: str) -> str:
    """Upper-case and drop everything that is not a letter or a digit."""
    return "".join(ch for ch in text.replace("ı", "I").upper() if ch.isalnum())


def format_plate(text: str, country: str | None = None) -> FormattedPlate:
    """Format plate text by its country's rules."""
    text = normalize(text)
    if not text:
        return FormattedPlate("", "", None)
    if country == "TR":
        return _format_turkish(text)
    if country == "NL":
        return _format_dutch(text)
    grammar = _GRAMMARS.get(country or "")
    if grammar is None:
        return FormattedPlate(text, text, None)
    match = grammar.match(text)
    if match is None:
        return FormattedPlate(text, text, False)
    return FormattedPlate(text, _SEPARATORS.get(country or "", " ").join(match.groups()), True)


def _format_turkish(text: str) -> FormattedPlate:
    match = _TR.match(text)
    if match is None:
        text = _repair_turkish(text) or text
        match = _TR.match(text)
    if match is None:
        return FormattedPlate(text, text, False)
    return FormattedPlate(text, " ".join(g for g in match.groups() if g), True)


def _repair_turkish(text: str) -> str | None:
    """Swap look-alike characters, but only if exactly one reading is legal."""
    shape = _TR_SHAPE.match(text)
    if shape is None:
        return None
    province, rest = shape[1].translate(_TO_DIGIT), shape[2]
    candidates: dict[str, int] = {}
    for letters in (1, 2, 3):
        fixed = (
            province + rest[:letters].translate(_TO_LETTER) + rest[letters:].translate(_TO_DIGIT)
        )
        if _TR.match(fixed):
            candidates[fixed] = sum(a != b for a, b in zip(fixed, text, strict=True))
    if not candidates:
        return None
    fewest = min(candidates.values())
    best = [fixed for fixed, changes in candidates.items() if changes == fewest]
    return best[0] if len(best) == 1 else None


def _format_dutch(text: str) -> FormattedPlate:
    groups = re.findall(r"[A-Z]+|\d+", text)
    if len(text) != 6 or len(groups) not in (2, 3):
        return FormattedPlate(text, text, False)
    if len(groups) == 2:  # e.g. GBBB01 or 12ABCD: the four-long run splits in half
        groups = [part for g in groups for part in ((g[:2], g[2:]) if len(g) == 4 else (g,))]
    return FormattedPlate(text, "-".join(groups), len(groups) == 3)
