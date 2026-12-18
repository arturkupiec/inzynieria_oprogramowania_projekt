"""
PII detection for Polish and English transcripts covering all 9 PiiType categories
(WF-18, NF-05, PDF Section 7.2):
  - person_name
  - pesel (11 digits + official checksum [1,3,7,9,1,3,7,9,1,3] + calendar date)
  - address
  - phone
  - email (written and spoken ASR forms)
  - document_number (Polish ID card with checksum, passport, contextual IDs)
  - bank_account (Polish NRB 26 digits + full IBAN with ISO 7064 mod 97 == 1)
  - license_plate (Polish & EU patterns)
  - birth_date (numeric & Polish/English month names with birth context)

Combines Microsoft Presidio (MIT) + spaCy (pl_core_news_sm/md, en_core_web_sm — MIT)
with custom Presidio PatternRecognizers and deterministic high-recall validators.
"""

from __future__ import annotations

import calendar
import logging
import re
from dataclasses import dataclass
from typing import Any

from shared.enums import PiiType, SpeechAction, TrackSource

from audio_worker.types import AsrSegment, PiiMatch, SpeechSegmentRecord, WordTimestamp

logger = logging.getLogger(__name__)

PESEL_WEIGHTS = (1, 3, 7, 9, 1, 3, 7, 9, 1, 3)

# Official Polish ID card (dowód osobisty) series letter values A=10..Z=35
_DOC_LETTER_VALUES = {chr(ord("A") + i): 10 + i for i in range(26)}
_DOC_WEIGHTS = (7, 3, 1, 9, 7, 3, 1, 7, 3)

# Valid Polish license plate voivodeship first letters
_PL_PLATE_FIRST_LETTERS = "BCDEFGKLNOPRSTWZ"

# Curated high-frequency Polish & English first names (ASCII & Polish diacritics,
# including common inflected Polish vocative/genitive/instrumental endings) for
# high-recall fallback when spaCy models are absent or ASR misses capitalization.
_COMMON_FIRST_NAMES = {
    # Polish male
    "adam", "adama", "adrian", "aleksander", "aleksandra", "andrzej", "andrzeja",
    "antoni", "artur", "artura", "bartek", "bartłomiej", "bartosz", "błażej",
    "cezary", "damian", "daniel", "dariusz", "dawid", "dominik", "edward",
    "filip", "franciszek", "grzegorz", "grzegorza", "henryk", "hubert", "igor",
    "jacek", "jakub", "jakuba", "jan", "jana", "janusz", "jarosław", "jerzy",
    "józef", "kacper", "kamil", "karol", "karola", "kazimierz", "konrad",
    "krystian", "krzysztof", "krzysztofa", "leszek", "łukasz", "łukasza",
    "maciej", "macieja", "maksymilian", "marcin", "marcina", "marek", "marka",
    "mariusz", "mateusz", "mateusza", "michał", "michała", "mikołaj", "mirosław",
    "norbert", "olivier", "oskar", "patryk", "paweł", "pawła", "piotr", "piotra",
    "przemysław", "radosław", "rafał", "rafała", "robert", "roberta", "roman",
    "ryszard", "sebastian", "sławomir", "stanisław", "stefan", "szymon", "tadeusz",
    "tomasz", "tomasza", "wiktor", "wojciech", "wojciecha", "zbigniew", "zdzisław",
    # Polish female
    "agata", "agnieszka", "agnieszki", "aleksandra", "alicja", "amelia", "aneta",
    "angelika", "anna", "anny", "annie", "anną", "barbara", "barbary", "beata",
    "bożena", "celina", "dagmara", "danuta", "daria", "dominika", "dorota",
    "edyta", "eliza", "elżbieta", "emilia", "ewa", "ewy", "gabriela", "grażyna",
    "halina", "hanna", "helena", "ilona", "irena", "iwona", "izabela", "jadwiga",
    "janina", "joanna", "joanny", "jolanta", "julia", "justyna", "kamila",
    "karolina", "katarzyna", "katarzyny", "kinga", "klaudia", "kornelia",
    "krystyna", "laura", "lena", "lidia", "lucyna", "magda", "magdalena",
    "maja", "małgorzata", "małgorzaty", "maria", "marii", "mariola", "marlena",
    "marta", "marty", "martyna", "marzena", "milena", "monika", "moniki",
    "natalia", "nina", "olga", "oliwia", "patrycja", "paulina", "renata",
    "roksana", "róża", "sabina", "sandra", "sara", "sofia", "sylwia", "teresa",
    "urszula", "wanda", "weronika", "wiktoria", "wioletta", "zofia", "zuzanna",
    # English common
    "alex", "alexander", "alice", "amanda", "andrew", "angela", "anthony",
    "ashley", "benjamin", "brandon", "brian", "catherine", "charles", "charlotte",
    "chris", "christopher", "claire", "david", "diana", "donald", "dylan",
    "elizabeth", "emily", "emma", "eric", "ethan", "frank", "george", "grace",
    "hannah", "harry", "henry", "isabella", "jack", "jacob", "james", "jane",
    "jason", "jennifer", "jessica", "john", "jonathan", "joseph", "joshua",
    "karen", "kate", "katherine", "kevin", "kimberly", "laura", "liam", "lisa",
    "lucas", "lucy", "mark", "mary", "matthew", "megan", "melissa", "michael",
    "michelle", "nancy", "nathan", "nicholas", "nicole", "noah", "oliver",
    "olivia", "patricia", "patrick", "paul", "peter", "rachel", "rebecca",
    "richard", "robert", "ryan", "samantha", "samuel", "sarah", "scott",
    "sophia", "stephanie", "stephen", "steven", "susan", "thomas", "timothy",
    "victoria", "william",
}

_NON_SURNAME_WORDS = {
    "jest", "ma", "był", "była", "będzie", "się", "nie", "tak", "tutaj", "tam",
    "który", "która", "mieszka", "pracuje", "dzwoni", "mówi", "powiedział",
    "podaje", "małpa", "kropka", "ulica", "pesel", "numer", "telefon", "adres",
    "is", "was", "has", "had", "will", "not", "here", "there", "who", "lives",
    "works", "said", "says", "at", "dot", "street", "road", "avenue", "and",
    "the", "from", "with", "for", "that", "this", "in", "on", "to", "of",
}

# Spoken Polish/English digit map for ASR PESEL normalization
_SPOKEN_DIGITS = {
    "zero": "0", "jeden": "1", "raz": "1", "dwa": "2", "trzy": "3", "cztery": "4",
    "pięć": "5", "piec": "5", "sześć": "6", "szesc": "6", "siedem": "7",
    "osiem": "8", "dziewięć": "9", "dziewiec": "9",
    "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}

# Full Polish & English spoken number words (units, teens, tens, hundreds, thousands)
# used to normalize ASR transcripts while preserving original character spans.
_SPOKEN_UNITS: dict[str, int] = {
    "zero": 0, "zerem": 0, "oh": 0,
    "jeden": 1, "jednego": 1, "jednym": 1, "pierwszy": 1, "pierwszego": 1, "one": 1, "first": 1,
    "dwa": 2, "dwie": 2, "dwóch": 2, "dwoch": 2, "drugi": 2, "drugiego": 2, "two": 2, "second": 2,
    "trzy": 3, "trzech": 3, "trzeci": 3, "trzeciego": 3, "three": 3, "third": 3,
    "cztery": 4, "czterech": 4, "czwarty": 4, "czwartego": 4, "four": 4, "fourth": 4,
    "pięć": 5, "piec": 5, "pięciu": 5, "pieciu": 5, "piąty": 5, "piątego": 5, "five": 5, "fifth": 5,
    "sześć": 6, "szesc": 6, "sześciu": 6, "szesciu": 6, "szósty": 6, "szóstego": 6, "six": 6, "sixth": 6,
    "siedem": 7, "siedmiu": 7, "siódmy": 7, "siódmego": 7, "seven": 7, "seventh": 7,
    "osiem": 8, "ośmiu": 8, "osmiu": 8, "ósmy": 8, "ósmego": 8, "eight": 8, "eighth": 8,
    "dziewięć": 9, "dziewiec": 9, "dziewięciu": 9, "dziewieciu": 9, "dziewiąty": 9, "dziewiątego": 9, "nine": 9, "ninth": 9,
}

_SPOKEN_TEENS: dict[str, int] = {
    "dziesięć": 10, "dziesiec": 10, "dziesięciu": 10, "dziesiąty": 10, "dziesiątego": 10, "ten": 10,
    "jedenaście": 11, "jedenascie": 11, "jedenastu": 11, "jedenasty": 11, "jedenastego": 11, "eleven": 11,
    "dwanaście": 12, "dwanascie": 12, "dwunastu": 12, "dwunasty": 12, "dwunastego": 12, "twelve": 12,
    "trzynaście": 13, "trzynascie": 13, "trzynastu": 13, "trzynasty": 13, "trzynastego": 13, "thirteen": 13,
    "czternaście": 14, "czternascie": 14, "czternastu": 14, "czternasty": 14, "czternastego": 14, "fourteen": 14,
    "piętnaście": 15, "pietnascie": 15, "piętnastu": 15, "piętnasty": 15, "piętnastego": 15, "fifteen": 15,
    "szesnaście": 16, "szesnascie": 16, "szesnastu": 16, "szesnasty": 16, "szesnastego": 16, "sixteen": 16,
    "siedemnaście": 17, "siedemnascie": 17, "siedemnastu": 17, "siedemnasty": 17, "siedemnastego": 17, "seventeen": 17,
    "osiemnaście": 18, "osiemnascie": 18, "osiemnastu": 18, "osiemnasty": 18, "osiemnastego": 18, "eighteen": 18,
    "dziewiętnaście": 19, "dziewietnascie": 19, "dziewiętnastu": 19, "dziewiętnasty": 19, "dziewiętnastego": 19, "nineteen": 19,
}

_SPOKEN_TENS: dict[str, int] = {
    "dwadzieścia": 20, "dwadziescia": 20, "dwudziestu": 20, "dwudziesty": 20, "dwudziestego": 20, "twenty": 20,
    "trzydzieści": 30, "trzydziesci": 30, "trzydziestu": 30, "trzydziesty": 30, "trzydziestego": 30, "thirty": 30,
    "czterdzieści": 40, "czterdziesci": 40, "czterdziestu": 40, "czterdziesty": 40, "czterdziestego": 40, "forty": 40,
    "pięćdziesiąt": 50, "piecdziesiat": 50, "pięćdziesięciu": 50, "pięćdziesiąty": 50, "pięćdziesiątego": 50, "fifty": 50,
    "sześćdziesiąt": 60, "szescdziesiat": 60, "sześćdziesięciu": 60, "sześćdziesiąty": 60, "sześćdziesiątego": 60, "sixty": 60,
    "siedemdziesiąt": 70, "siedemdziesiat": 70, "siedemdziesięciu": 70, "siedemdziesiąty": 70, "siedemdziesiątego": 70, "seventy": 70,
    "osiemdziesiąt": 80, "osiemdziesiat": 80, "osiemdziesięciu": 80, "osiemdziesiąty": 80, "osiemdziesiątego": 80, "eighty": 80,
    "dziewięćdziesiąt": 90, "dziewiecdziesiat": 90, "dziewięćdziesięciu": 90, "dziewięćdziesiąty": 90, "dziewięćdziesiątego": 90, "ninety": 90,
}

_SPOKEN_HUNDREDS: dict[str, int] = {
    "sto": 100, "stu": 100, "setny": 100, "setnego": 100,
    "dwieście": 200, "dwiescie": 200, "dwustu": 200,
    "trzysta": 300, "trzystu": 300,
    "czterysta": 400, "czterystu": 400,
    "pięćset": 500, "piecset": 500, "pięciuset": 500,
    "sześćset": 600, "szescset": 600, "sześciuset": 600,
    "siedemset": 700, "siedmiuset": 700,
    "osiemset": 800, "ośmiuset": 800, "osmiuset": 800,
    "dziewięćset": 900, "dziewiecset": 900, "dziewięciuset": 900,
}

_SPOKEN_THOUSANDS = {"tysiąc": 1000, "tysiac": 1000, "tysiące": 1000, "tysiace": 1000, "tysięcy": 1000, "tysiecy": 1000, "thousand": 1000}

# Phonetic Polish letter names used when dictating license plates (only in plate context)
_PHONETIC_PLATE_LETTERS: dict[str, str] = {
    "a": "A", "be": "B", "ce": "C", "de": "D", "e": "E", "ef": "F",
    "gie": "G", "ha": "H", "i": "I", "jot": "J", "ka": "K", "el": "L",
    "em": "M", "en": "N", "o": "O", "pe": "P", "ku": "Q", "er": "R",
    "es": "S", "te": "T", "u": "U", "fał": "V", "wu": "W", "iks": "X",
    "igrek": "Y", "zet": "Z",
}

_NORM_TOKEN_RE = re.compile(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+|\d+|[^\w\s]|\s+")


def _classify_number_word(tok: str) -> tuple[str, int] | None:
    if tok in _SPOKEN_UNITS:
        return ("unit", _SPOKEN_UNITS[tok])
    if tok in _SPOKEN_TEENS:
        return ("teen", _SPOKEN_TEENS[tok])
    if tok in _SPOKEN_TENS:
        return ("ten", _SPOKEN_TENS[tok])
    if tok in _SPOKEN_HUNDREDS:
        return ("hundred", _SPOKEN_HUNDREDS[tok])
    if tok in _SPOKEN_THOUSANDS:
        return ("thousand", 1000)
    return None


def _normalize_spoken_numbers_with_map(text: str) -> tuple[str, list[tuple[int, int]]]:
    """
    Convert spoken Polish/English numbers (including tens, hundreds like 'dwieście',
    and years like 'tysiąc dziewięćset dziewięćdziesiąt') into digit strings while
    returning a per-character `(orig_start, orig_end)` index map back into `text`.
    """
    tokens = list(_NORM_TOKEN_RE.finditer(text))
    norm_chars: list[str] = []
    char_map: list[tuple[int, int]] = []

    def _emit(piece: str, o_start: int, o_end: int) -> None:
        for ch in piece:
            norm_chars.append(ch)
            char_map.append((o_start, o_end))

    acc_val: int | None = None
    acc_stage = 0  # 4=thousand, 3=hundred, 2=ten, 1=unit/teen
    acc_start = 0
    acc_end = 0
    pending_ws: tuple[str, int, int] | None = None

    def _flush_acc() -> None:
        nonlocal acc_val, acc_stage
        if acc_val is not None:
            _emit(str(acc_val), acc_start, acc_end)
            acc_val = None
            acc_stage = 0

    def _flush_ws() -> None:
        nonlocal pending_ws
        if pending_ws is not None:
            _emit(pending_ws[0], pending_ws[1], pending_ws[2])
            pending_ws = None

    for idx, m in enumerate(tokens):
        tok_raw = m.group(0)
        t_start, t_end = m.start(), m.end()

        if tok_raw.isspace():
            if acc_val is not None:
                pending_ws = (tok_raw, t_start, t_end)
            else:
                _emit(tok_raw, t_start, t_end)
            continue

        low = tok_raw.lower()

        # Handle "plus" immediately preceding a spoken/digit number (e.g. "+48")
        if low == "plus" and idx + 1 < len(tokens):
            next_idx = idx + 1
            while next_idx < len(tokens) and tokens[next_idx].group(0).isspace():
                next_idx += 1
            if next_idx < len(tokens):
                nxt = tokens[next_idx].group(0)
                if nxt.isdigit() or _classify_number_word(nxt.lower()) is not None:
                    _flush_acc()
                    _flush_ws()
                    _emit("+", t_start, t_end)
                    continue

        # Handle English "hundred" after a unit (e.g., "two hundred")
        if low == "hundred" and acc_val is not None and 1 <= acc_val <= 9 and acc_stage <= 1:
            acc_val = acc_val * 100
            acc_stage = 3
            acc_end = t_end
            pending_ws = None
            continue

        num_info = _classify_number_word(low)
        if num_info is not None:
            kind, val = num_info
            if kind == "unit" and val == 0:
                _flush_acc()
                _flush_ws()
                _emit("0", t_start, t_end)
                continue

            if kind == "thousand":
                if acc_val is not None and 1 <= acc_val <= 9 and acc_stage == 1:
                    acc_val = acc_val * 1000
                elif acc_val is None:
                    acc_val = 1000
                else:
                    _flush_acc()
                    _flush_ws()
                    acc_val = 1000
                    acc_start = t_start
                acc_stage = 4
                acc_end = t_end
                pending_ws = None
                continue

            stage = {"hundred": 3, "ten": 2, "teen": 1, "unit": 1}[kind]
            if acc_val is not None and acc_stage > stage and not (acc_stage == 2 and kind == "teen"):
                acc_val += val
                acc_stage = stage
                acc_end = t_end
                pending_ws = None
            else:
                _flush_acc()
                _flush_ws()
                acc_val = val
                acc_stage = stage
                acc_start = t_start
                acc_end = t_end
            continue

        # Non-number token
        _flush_acc()
        _flush_ws()
        _emit(tok_raw, t_start, t_end)

    _flush_acc()
    _flush_ws()
    return "".join(norm_chars), char_map


def validate_pesel(candidate: str) -> bool:
    """
    Validate a Polish PESEL number:
      - Exactly 11 digits after stripping spaces, hyphens, and dots.
      - Valid encoded century/month/day date.
      - Official weighted checksum [1, 3, 7, 9, 1, 3, 7, 9, 1, 3].
    """
    digits = re.sub(r"[\s\-\.]", "", candidate)
    if len(digits) != 11 or not digits.isdigit():
        return False

    nums = [int(ch) for ch in digits]

    # Checksum validation
    total = sum(d * w for d, w in zip(nums[:10], PESEL_WEIGHTS))
    expected_check = (10 - (total % 10)) % 10
    if nums[10] != expected_check:
        return False

    # Calendar date validation (centuries 1800..2299)
    yy = int(digits[0:2])
    mm_raw = int(digits[2:4])
    dd = int(digits[4:6])

    if 1 <= mm_raw <= 12:
        year, month = 1900 + yy, mm_raw
    elif 21 <= mm_raw <= 32:
        year, month = 2000 + yy, mm_raw - 20
    elif 41 <= mm_raw <= 52:
        year, month = 2100 + yy, mm_raw - 40
    elif 61 <= mm_raw <= 72:
        year, month = 2200 + yy, mm_raw - 60
    elif 81 <= mm_raw <= 92:
        year, month = 1800 + yy, mm_raw - 80
    else:
        return False

    max_day = calendar.monthrange(year, month)[1]
    return 1 <= dd <= max_day


def validate_iban_nrb(candidate: str) -> bool:
    """
    Validate a Polish NRB (26 digits) or international IBAN using ISO 7064 mod 97 == 1.
    Allows spaces and hyphens between digit groups.
    """
    cleaned = re.sub(r"[\s\-]", "", candidate).upper()
    if len(cleaned) == 26 and cleaned.isdigit():
        # Polish NRB -> prepend PL country code
        iban = "PL" + cleaned
    elif re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", cleaned):
        iban = cleaned
        # Enforce exact length for Polish IBAN (28 chars)
        if iban.startswith("PL") and len(iban) != 28:
            return False
    else:
        return False

    rearranged = iban[4:] + iban[:4]
    expanded = []
    for ch in rearranged:
        if ch.isdigit():
            expanded.append(ch)
        elif "A" <= ch <= "Z":
            expanded.append(str(ord(ch) - ord("A") + 10))
        else:
            return False

    remainder = 0
    for digit_chunk in expanded:
        for ch in digit_chunk:
            remainder = (remainder * 10 + int(ch)) % 97
    return remainder == 1


def validate_polish_id_card(candidate: str) -> bool:
    """Validate official Polish ID card (dowód osobisty) 3-letter + 6-digit checksum."""
    cleaned = re.sub(r"[\s\-]", "", candidate).upper()
    if not re.fullmatch(r"[A-Z]{3}\d{6}", cleaned):
        return False
    vals = [_DOC_LETTER_VALUES[ch] for ch in cleaned[:3]] + [int(ch) for ch in cleaned[3:]]
    # Position 3 (first digit) is the check digit
    weighted = sum(v * w for i, (v, w) in enumerate(zip(vals, _DOC_WEIGHTS)) if i != 3)
    return (weighted % 10) == vals[3]


# --- Compiled regex patterns for all 9 PII categories ---

# PESEL: 11 digits allowing spaces/hyphens/dots between digits or groups
_PESEL_CANDIDATE_RE = re.compile(
    r"(?<!\d)(?:\d[\s\-\.]?){10}\d(?!\d)"
)

# IBAN (country code + check + BBAN) or Polish 26-digit NRB
_IBAN_CANDIDATE_RE = re.compile(
    r"(?<![A-Z0-9])[A-Z]{2}\d{2}(?:[\s\-]?[A-Z0-9]){11,30}(?![A-Z0-9])",
    re.IGNORECASE,
)
_NRB_CANDIDATE_RE = re.compile(
    r"(?<!\d)(?:\d[\s\-]?){25}\d(?!\d)"
)

# Email (standard + spoken ASR)
_EMAIL_RE = re.compile(
    r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b"
)
_SPOKEN_EMAIL_RE = re.compile(
    r"\b([a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ._\-]+(?:\s+(?:kropka|dot)\s+[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ._\-]+)?)\s+"
    r"(?:małpa|malpa|at)\s+"
    r"([a-zA-Z0-9\-]+)\s+(?:kropka|dot)\s+(pl|com|org|net|eu|gov|edu|info|co\.uk)\b",
    re.IGNORECASE,
)

# Phone numbers (PL & international, including spoken-normalized digit sequences)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:"
    r"(?:\+|00)\s?\d{1,3}[\s\-]?(?:\(?\d{1,3}\)?[\s\-]?){2,6}\d{1,4}"
    r"|\(?\d{2}\)?[\s\-]\d{3}[\s\-]\d{2}[\s\-]\d{2}"
    r"|[4-9](?:[\s\-]?\d){8}"
    r")(?!\d)"
)
_PHONE_CONTEXT_RE = re.compile(
    r"(?:telefon(?:u|em|iczny|y)?|numer(?:em)?\s+telefonu|nr\.?\s*tel(?:efonu)?|tel\.?|"
    r"kom[óo]rk(?:a|owy|i|ę)?|stacjonarn(?:y|ego)|zadzwo[ńn]|dzwo[ńn](?:i[ćc])?|"
    r"kontakt(?:owy)?|phone(?:\s+number)?|mobile|cell(?:\s+phone)?|call(?:\s+me)?)"
    r"(?:\s+(?:to|jest|pod|pod\s+numer(?:em)?|na|nr|is|at))?[\s:,\-]{1,10}"
    r"((?:\+|00)?\s?\(?\d{1,4}\)?(?:[\s\-\.]?\d){6,14})\b",
    re.IGNORECASE,
)

# Document numbers: Polish ID card (3 letters + 6 digits), Passport (2 letters + 7 digits), contextual
_PL_ID_CARD_RE = re.compile(r"\b[A-Z]{3}[\s\-]?\d{6}\b")
_PL_PASSPORT_RE = re.compile(r"\b[A-Z]{2}[\s\-]?\d{7}\b")
_DOC_CONTEXT_RE = re.compile(
    r"(?:dowód(?:\s+osobisty)?|dowodu(?:\s+osobistego)?|paszport(?:u|em)?|"
    r"prawo\s+jazdy|numer\s+dokumentu|seria\s+i\s+numer|legitymacj[ai]|"
    r"passport(?:\s+number)?|id\s+number|document\s+number|driver'?s?\s+licen[cs]e)"
    r"(?:\s+(?:seria|numer|nr|to|jest|is))?[\s:,\-]{1,8}([A-Z0-9]{2,4}[\s\-]?[A-Z0-9]{4,9})\b",
    re.IGNORECASE,
)

# License plates (PL & EU, including spoken/spaced forms)
_PL_PLATE_RE = re.compile(
    rf"\b([{_PL_PLATE_FIRST_LETTERS}][A-Z]{{1,2}})[\s\-]((?:[A-Z0-9][\s\-]?){{3,4}}[A-Z0-9])\b"
)
_PLATE_CONTEXT_RE = re.compile(
    r"(?:tablic[aeąy]|rejestracj[aęi]|(?:numer|nr\.?)\s+rejestracyjn[yae]|blach[ay]|samoch[oó]d|auto|pojazd|"
    r"license\s+plate|number\s+plate|registration(?:\s+number)?)"
    r"(?:\s+(?:to|jest|ma|o|numer|nr|is))?[\s:,\-]{1,20}"
    r"([A-Z]{1,3}[\s\-]?[A-Z0-9]{2,5}(?:[\s\-]?[A-Z0-9]{1,4})?)\b",
    re.IGNORECASE,
)
_SPOKEN_PLATE_TRIGGER_RE = re.compile(
    r"\b(?:tablic[aeąy](?:\s+rejestracyjn[aeąy])?|rejestracj[aęi]|"
    r"(?:numer|nr\.?)\s+rejestracyjn[yae]|blach[ay]|samoch[oó]d|auto|pojazd|"
    r"license\s+plate|number\s+plate|registration(?:\s+number)?)"
    r"(?:\s+(?:to|jest|ma|o|numer|nr|is))?[\s:,\-]+",
    re.IGNORECASE,
)

# Addresses (Polish street/postal & English street addresses)
_PL_STREET_ADDRESS_RE = re.compile(
    r"\b(?:ul\.|ulica|ulicy|ulicę|al\.|aleja|alei|aleją|os\.|osiedle|osiedlu|pl\.|plac|placu)\s+"
    r"[A-ZĄĆĘŁŃÓŚŹŻa-ząćęłńóśźż][A-ZĄĆĘŁŃÓŚŹŻa-ząćęłńóśźż0-9.\-]*"
    r"(?:\s+[A-ZĄĆĘŁŃÓŚŹŻa-ząćęłńóśźż0-9.\-]+){0,3}"
    r"(?:\s+\d+[A-Za-z]?(?:\s*(?:/|m\.|lok\.|mieszkania?)\s*\d+[A-Za-z]?)?)?",
    re.IGNORECASE,
)
_PL_POSTAL_CITY_RE = re.compile(
    r"\b\d{2}-\d{3}(?:\s+[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]+(?:[\s\-][A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]+)?)?\b"
)
_EN_STREET_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Z][a-zA-Z0-9.\-]+(?:\s+[A-Z][a-zA-Z0-9.\-]+){0,3}\s+"
    r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Lane|Ln\.?|Drive|Dr\.?|Court|Ct\.?|Way|Terrace|Place|Pl\.?)"
    r"(?:,?\s*(?:Apt\.?|Suite|Ste\.?|Unit|#)\s*[A-Za-z0-9\-]+)?\b",
    re.IGNORECASE,
)
_RESIDENCE_CONTEXT_RE = re.compile(
    r"(?:mieszkam\s+(?:w|na|przy)|adres(?:\s+zamieszkania)?(?:\s+to)?|zamieszkał[ay]\s+(?:w|przy)|"
    r"live\s+at|reside\s+at|my\s+address\s+is)\s+([^.,;!\n]{4,60})",
    re.IGNORECASE,
)

# Birth dates (requires birth context to avoid false positives on generic dates)
_PL_MONTHS = (
    r"stycznia|styczeń|styczen|lutego|luty|marca|marzec|kwietnia|kwiecień|kwiecien|"
    r"maja|maj|czerwca|czerwiec|lipca|lipiec|sierpnia|sierpień|sierpien|"
    r"września|wrzesnia|wrzesień|wrzesien|października|pazdziernika|październik|pazdziernik|"
    r"listopada|listopad|grudnia|grudzień|grudzien"
)
_EN_MONTHS = (
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan\.?|feb\.?|mar\.?|apr\.?|jun\.?|jul\.?|aug\.?|sep\.?|sept\.?|oct\.?|nov\.?|dec\.?"
)
_DATE_VALUE_PAT = (
    rf"(?:\d{{1,2}}[.\-/\s]\d{{1,2}}[.\-/\s](?:19|20)\d{{2}}"
    rf"|(?:19|20)\d{{2}}[.\-/\s]\d{{1,2}}[.\-/\s]\d{{1,2}}"
    rf"|\d{{1,2}}\s+(?:{_PL_MONTHS}|{_EN_MONTHS})\s+(?:(?:19|20)?\d{{2}})(?:\s*r\.?|\s*roku)?"
    rf"|(?:{_EN_MONTHS})\s+\d{{1,2}},?\s+(?:19|20)\d{{2}})"
)
_BIRTH_DATE_RE = re.compile(
    r"(?:data\s+urodzenia|data\s+ur\.?|urodzon[yae]|urodzi[łl](?:em|am)?(?:\s+si[ęe])?|"
    r"ur\.|urodziny|rok\s+urodzenia|dzie[ńn]\s+urodzenia|"
    r"przyszed[łl](?:em)?\s+na\s+[śs]wiat|przysz[łl]am\s+na\s+[śs]wiat|"
    r"date\s+of\s+birth|birth\s*date|born(?:\s+on)?|dob|birthday)"
    rf"(?:\s+(?:dnia|dn\.|w\s+dniu|to|jest|mam|w\s+roku|is|on|w|na))?[\s:,\-]{{1,10}}({_DATE_VALUE_PAT})\b",
    re.IGNORECASE,
)

# Person names (contextual + common first name + surname)
# Note: Only the intro trigger is case-insensitive; name tokens require capitalization
# and reject all-caps acronyms (like PESEL, IBAN, NRB).
_NAME_WORD = r"[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]{1,24}(?:-[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]{1,24})?"
_NAME_INTRO_RE = re.compile(
    r"\b(?i:nazywam\s+si[ęe]|imi[ęe]\s+i\s+nazwisko(?:\s+to)?|jestem|"
    r"pan|pani|pana|pani[ąa]|panu|państwa|my\s+name\s+is|i\s+am|i'm|"
    r"mr\.?|mrs\.?|ms\.?|dr\.?)\s+"
    rf"({_NAME_WORD}(?:\s+{_NAME_WORD}){{1,2}})\b"
)
_CAPITALIZED_PAIR_RE = re.compile(rf"\b({_NAME_WORD})\s+({_NAME_WORD})\b")

# Spoken PESEL after "PESEL" keyword
_SPOKEN_PESEL_TRIGGER_RE = re.compile(r"\bpesel(?:\s+to|\s+numer)?[\s:,]+", re.IGNORECASE)

# Priority order when resolving overlapping PII spans (higher = preferred)
_PII_PRIORITY: dict[PiiType, int] = {
    PiiType.BANK_ACCOUNT: 100,
    PiiType.PESEL: 95,
    PiiType.EMAIL: 90,
    PiiType.DOCUMENT_NUMBER: 85,
    PiiType.BIRTH_DATE: 80,
    PiiType.LICENSE_PLATE: 75,
    PiiType.PHONE: 70,
    PiiType.ADDRESS: 65,
    PiiType.PERSON_NAME: 60,
}

_BIRTH_CONTEXT_KEYWORDS = (
    "urodz", "ur.", "data ur", "rok urodzenia", "dzień urodzenia", "na świat",
    "data urodzenia", "born", "date of birth", "birth date", "dob", "birthday",
)
_ADDRESS_CONTEXT_KEYWORDS = (
    "ul.", "ulica", "ulicy", "aleja", "al.", "osiedl", "os.", "plac", "pl.",
    "mieszkam", "adres", "kod pocztowy", "street", "avenue", "road", "live at",
    "address", "reside",
)


def _build_presidio_analyzer() -> Any | None:
    """
    Build a local Presidio AnalyzerEngine backed by spaCy PL and EN models
    plus custom Polish PatternRecognizers. Returns None cleanly if Presidio or
    spaCy models are not installed in the current environment.
    """
    try:
        import spacy  # type: ignore
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer  # type: ignore
        from presidio_analyzer.nlp_engine import NlpEngineProvider  # type: ignore
    except ImportError:
        logger.debug("presidio-analyzer lub spacy niedostępne — używam wbudowanego silnika regułowego")
        return None

    models_cfg: list[dict[str, str]] = []
    for pl_model in ("pl_core_news_md", "pl_core_news_sm"):
        if spacy.util.is_package(pl_model):
            models_cfg.append({"lang_code": "pl", "model_name": pl_model})
            break
    for en_model in ("en_core_web_sm", "en_core_web_md"):
        if spacy.util.is_package(en_model):
            models_cfg.append({"lang_code": "en", "model_name": en_model})
            break

    if not models_cfg:
        logger.info("Brak pobranych modeli spaCy (pl_core_news_sm/md, en_core_web_sm) — tryb regułowy")
        return None

    try:
        provider = NlpEngineProvider(
            nlp_configuration={"nlp_engine_name": "spacy", "models": models_cfg}
        )
        nlp_engine = provider.create_engine()
        supported_langs = [m["lang_code"] for m in models_cfg]
        analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=supported_langs)

        # Register custom Polish/EU Presidio PatternRecognizers for all languages loaded
        for lang in supported_langs:
            analyzer.registry.add_recognizer(
                PatternRecognizer(
                    supported_entity="PL_PESEL",
                    supported_language=lang,
                    patterns=[
                        Pattern(
                            name="pl_pesel_pattern",
                            regex=r"(?<!\d)(?:\d[\s\-\.]?){10}\d(?!\d)",
                            score=0.5,
                        )
                    ],
                    context=["pesel", "numer pesel"],
                )
            )
            analyzer.registry.add_recognizer(
                PatternRecognizer(
                    supported_entity="PL_BANK_ACCOUNT",
                    supported_language=lang,
                    patterns=[
                        Pattern(
                            name="pl_nrb_pattern",
                            regex=r"(?<!\d)(?:\d[\s\-]?){25}\d(?!\d)",
                            score=0.5,
                        ),
                        Pattern(
                            name="iban_pattern",
                            regex=r"\b[A-Z]{2}\d{2}(?:[\s\-]?[A-Z0-9]){11,30}\b",
                            score=0.6,
                        ),
                    ],
                    context=["konto", "rachunek", "nrb", "iban", "bank", "account"],
                )
            )
            analyzer.registry.add_recognizer(
                PatternRecognizer(
                    supported_entity="PL_DOCUMENT_NUMBER",
                    supported_language=lang,
                    patterns=[
                        Pattern(name="pl_id_card", regex=r"\b[A-Z]{3}[\s\-]?\d{6}\b", score=0.65),
                        Pattern(name="pl_passport", regex=r"\b[A-Z]{2}[\s\-]?\d{7}\b", score=0.55),
                    ],
                    context=["dowód", "dowodu", "paszport", "dokument", "passport", "id"],
                )
            )
            analyzer.registry.add_recognizer(
                PatternRecognizer(
                    supported_entity="PL_LICENSE_PLATE",
                    supported_language=lang,
                    patterns=[
                        Pattern(
                            name="pl_plate",
                            regex=rf"\b[{_PL_PLATE_FIRST_LETTERS}][A-Z]{{1,2}}[\s\-][A-Z0-9]{{4,5}}\b",
                            score=0.6,
                        )
                    ],
                    context=["tablica", "rejestracja", "samochód", "auto", "plate"],
                )
            )
            analyzer.registry.add_recognizer(
                PatternRecognizer(
                    supported_entity="PL_ADDRESS",
                    supported_language=lang,
                    patterns=[
                        Pattern(
                            name="pl_postal",
                            regex=r"\b\d{2}-\d{3}\b",
                            score=0.6,
                        )
                    ],
                    context=["ulica", "ul.", "adres", "kod", "mieszkam", "street"],
                )
            )

        logger.info("Zainicjalizowano Presidio AnalyzerEngine z modelami spaCy: %s", models_cfg)
        return analyzer
    except Exception as exc:
        logger.warning("Nie udało się uruchomić Presidio/spaCy (%s) — tryb regułowy", exc)
        return None


@dataclass
class _WordSpan:
    word: WordTimestamp
    start_char: int
    end_char: int


def _align_words_to_text(text: str, words: list[WordTimestamp]) -> list[_WordSpan]:
    """Map each WordTimestamp to its exact character span [start_char, end_char] inside text."""
    spans: list[_WordSpan] = []
    cursor = 0
    lower_text = text.lower()
    for w in words:
        token = w.word.strip()
        if not token:
            continue
        idx = lower_text.find(token.lower(), cursor)
        if idx == -1:
            # Strip outer punctuation and retry
            stripped = token.strip(".,!?;:\"'()[]")
            if stripped:
                idx = lower_text.find(stripped.lower(), cursor)
                if idx != -1:
                    spans.append(_WordSpan(word=w, start_char=idx, end_char=idx + len(stripped)))
                    cursor = idx + len(stripped)
                    continue
            # Fallback: advance to next non-space token
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            end_pos = min(len(text), cursor + len(token))
            spans.append(_WordSpan(word=w, start_char=cursor, end_char=end_pos))
            cursor = end_pos
        else:
            spans.append(_WordSpan(word=w, start_char=idx, end_char=idx + len(token)))
            cursor = idx + len(token)
    return spans


class PiiDetector:
    """
    Hybrid PII detector combining Microsoft Presidio + spaCy (PL/EN) with
    precision custom recognizers and cryptographic/algorithmic validators
    for all 9 `PiiType` categories.
    """

    def __init__(self, use_presidio: bool = True, analyzer: Any | None = None) -> None:
        self._analyzer = analyzer
        self._presidio_initialized = analyzer is not None
        self._use_presidio = use_presidio

    def _get_analyzer(self) -> Any | None:
        if not self._use_presidio:
            return None
        if not self._presidio_initialized:
            self._analyzer = _build_presidio_analyzer()
            self._presidio_initialized = True
        return self._analyzer

    def _detect_rule_based(self, text: str) -> list[PiiMatch]:
        matches: list[PiiMatch] = []
        norm_text, norm_map = _normalize_spoken_numbers_with_map(text)

        def _orig_span(n_start: int, n_end: int) -> tuple[int, int] | None:
            if n_start < 0 or n_end <= n_start or n_end > len(norm_map):
                return None
            return norm_map[n_start][0], norm_map[n_end - 1][1]

        def _add_norm_match(
            n_start: int,
            n_end: int,
            raw_slice: str,
            pii_type: PiiType,
            score: float,
        ) -> None:
            lead = len(raw_slice) - len(raw_slice.lstrip())
            trail = len(raw_slice) - len(raw_slice.rstrip())
            span = _orig_span(n_start + lead, n_end - trail)
            if span is None:
                return
            o_s, o_e = span
            matches.append(
                PiiMatch(
                    pii_type=pii_type,
                    text=text[o_s:o_e],
                    start_char=o_s,
                    end_char=o_e,
                    score=score,
                )
            )

        # 1. Bank accounts (NRB 26 digits + full IBAN mod 97)
        for m in _IBAN_CANDIDATE_RE.finditer(text):
            if validate_iban_nrb(m.group(0)):
                matches.append(
                    PiiMatch(
                        pii_type=PiiType.BANK_ACCOUNT,
                        text=m.group(0).strip(),
                        start_char=m.start(),
                        end_char=m.end(),
                        score=0.99,
                    )
                )
        for m in _NRB_CANDIDATE_RE.finditer(text):
            if validate_iban_nrb(m.group(0)):
                matches.append(
                    PiiMatch(
                        pii_type=PiiType.BANK_ACCOUNT,
                        text=m.group(0).strip(),
                        start_char=m.start(),
                        end_char=m.end(),
                        score=0.98,
                    )
                )

        # 2. PESEL (11 digits with checksum [1,3,7,9,1,3,7,9,1,3] + valid date)
        for m in _PESEL_CANDIDATE_RE.finditer(text):
            raw = m.group(0).strip()
            if validate_pesel(raw):
                matches.append(
                    PiiMatch(
                        pii_type=PiiType.PESEL,
                        text=raw,
                        start_char=m.start(),
                        end_char=m.end(),
                        score=0.99,
                    )
                )
        for m in _PESEL_CANDIDATE_RE.finditer(norm_text):
            if validate_pesel(m.group(0)):
                _add_norm_match(m.start(), m.end(), m.group(0), PiiType.PESEL, 0.96)

        # Spoken PESEL digits following "PESEL"
        for trig in _SPOKEN_PESEL_TRIGGER_RE.finditer(text):
            tail_start = trig.end()
            tail = text[tail_start : tail_start + 140]
            word_matches = list(re.finditer(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ0-9]+", tail))
            digits_buf: list[str] = []
            span_start: int | None = None
            span_end: int | None = None
            for wm in word_matches:
                tok = wm.group(0).lower()
                if tok.isdigit():
                    if span_start is None:
                        span_start = tail_start + wm.start()
                    digits_buf.extend(list(tok))
                    span_end = tail_start + wm.end()
                elif tok in _SPOKEN_DIGITS:
                    if span_start is None:
                        span_start = tail_start + wm.start()
                    digits_buf.append(_SPOKEN_DIGITS[tok])
                    span_end = tail_start + wm.end()
                else:
                    if digits_buf:
                        break
                if len(digits_buf) >= 11:
                    break
            if len(digits_buf) == 11 and span_start is not None and span_end is not None:
                joined = "".join(digits_buf)
                if validate_pesel(joined):
                    matches.append(
                        PiiMatch(
                            pii_type=PiiType.PESEL,
                            text=text[span_start:span_end],
                            start_char=span_start,
                            end_char=span_end,
                            score=0.95,
                        )
                    )

        # 3. Email (written & spoken ASR)
        for m in _EMAIL_RE.finditer(text):
            matches.append(
                PiiMatch(
                    pii_type=PiiType.EMAIL,
                    text=m.group(0),
                    start_char=m.start(),
                    end_char=m.end(),
                    score=0.98,
                )
            )
        for m in _SPOKEN_EMAIL_RE.finditer(text):
            matches.append(
                PiiMatch(
                    pii_type=PiiType.EMAIL,
                    text=m.group(0),
                    start_char=m.start(),
                    end_char=m.end(),
                    score=0.92,
                )
            )

        # 4. Document numbers (Polish ID card, passport, contextual)
        for m in _PL_ID_CARD_RE.finditer(text):
            val = m.group(0)
            ctx_window = text[max(0, m.start() - 40) : min(len(text), m.end() + 20)].lower()
            has_doc_ctx = any(
                k in ctx_window for k in ("dowód", "dowodu", "dokument", "seria", "id", "card")
            )
            if validate_polish_id_card(val) or has_doc_ctx:
                matches.append(
                    PiiMatch(
                        pii_type=PiiType.DOCUMENT_NUMBER,
                        text=val,
                        start_char=m.start(),
                        end_char=m.end(),
                        score=0.96 if validate_polish_id_card(val) else 0.85,
                    )
                )
        for m in _PL_PASSPORT_RE.finditer(text):
            val = m.group(0)
            ctx_window = text[max(0, m.start() - 40) : min(len(text), m.end() + 20)].lower()
            if any(k in ctx_window for k in ("paszport", "passport", "dokument", "document", "seria")):
                matches.append(
                    PiiMatch(
                        pii_type=PiiType.DOCUMENT_NUMBER,
                        text=val,
                        start_char=m.start(),
                        end_char=m.end(),
                        score=0.90,
                    )
                )
        for m in _DOC_CONTEXT_RE.finditer(text):
            val = m.group(1).strip()
            if any(ch.isdigit() for ch in val) and len(re.sub(r"[\s\-]", "", val)) >= 6:
                matches.append(
                    PiiMatch(
                        pii_type=PiiType.DOCUMENT_NUMBER,
                        text=val,
                        start_char=m.start(1),
                        end_char=m.end(1),
                        score=0.88,
                    )
                )

        # 5. License plates (PL & EU, including spoken/normalized forms)
        for m in _PL_PLATE_RE.finditer(norm_text):
            compact_suffix = re.sub(r"[\s\-]", "", m.group(2))
            if 4 <= len(compact_suffix) <= 5 and any(ch.isdigit() for ch in compact_suffix):
                _add_norm_match(m.start(), m.end(), m.group(0), PiiType.LICENSE_PLATE, 0.88)
        for m in _PLATE_CONTEXT_RE.finditer(norm_text):
            val = m.group(1).strip()
            if any(ch.isdigit() for ch in val) and any(ch.isalpha() for ch in val):
                _add_norm_match(m.start(1), m.end(1), m.group(1), PiiType.LICENSE_PLATE, 0.87)
        for trig in _SPOKEN_PLATE_TRIGGER_RE.finditer(norm_text):
            tail_start = trig.end()
            tail = norm_text[tail_start : tail_start + 90]
            parts: list[str] = []
            p_start: int | None = None
            p_end: int | None = None
            for wm in re.finditer(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ0-9]+", tail):
                tok = wm.group(0)
                low = tok.lower()
                piece: str | None = None
                if tok.isdigit():
                    piece = tok
                elif low in _PHONETIC_PLATE_LETTERS:
                    piece = _PHONETIC_PLATE_LETTERS[low]
                elif tok.isascii() and tok.isalpha() and len(tok) <= 3:
                    piece = tok.upper()
                else:
                    if parts:
                        break
                    continue

                cand_len = sum(len(x) for x in parts) + len(piece)
                if cand_len > 8:
                    break
                if p_start is None:
                    p_start = tail_start + wm.start()
                parts.append(piece)
                p_end = tail_start + wm.end()
                compact = "".join(parts)
                if len(compact) >= 7 and re.fullmatch(r"[A-Z]{1,3}[A-Z0-9]{4,5}", compact) and any(c.isdigit() for c in compact):
                    break

            if p_start is not None and p_end is not None:
                compact = "".join(parts)
                if (
                    5 <= len(compact) <= 8
                    and compact[0].isalpha()
                    and any(c.isdigit() for c in compact)
                    and re.fullmatch(r"[A-Z]{1,3}[A-Z0-9]{3,6}", compact)
                ):
                    _add_norm_match(
                        p_start, p_end, norm_text[p_start:p_end], PiiType.LICENSE_PLATE, 0.86
                    )

        # 6. Birth dates (raw & spoken-number normalized)
        for m in _BIRTH_DATE_RE.finditer(norm_text):
            _add_norm_match(m.start(1), m.end(1), m.group(1), PiiType.BIRTH_DATE, 0.93)

        # 7. Phone numbers (raw, spoken-normalized, and context-triggered; filtered against PESEL/NRB overlaps)
        for m in _PHONE_RE.finditer(norm_text):
            digits_only = re.sub(r"\D", "", m.group(0))
            if 9 <= len(digits_only) <= 15:
                _add_norm_match(m.start(), m.end(), m.group(0), PiiType.PHONE, 0.85)
        for m in _PHONE_CONTEXT_RE.finditer(norm_text):
            digits_only = re.sub(r"\D", "", m.group(1))
            if 9 <= len(digits_only) <= 15:
                _add_norm_match(m.start(1), m.end(1), m.group(1), PiiType.PHONE, 0.90)

        # 8. Addresses
        for m in _PL_STREET_ADDRESS_RE.finditer(text):
            matches.append(
                PiiMatch(
                    pii_type=PiiType.ADDRESS,
                    text=m.group(0).strip(),
                    start_char=m.start(),
                    end_char=m.end(),
                    score=0.90,
                )
            )
        for m in _PL_POSTAL_CITY_RE.finditer(text):
            matches.append(
                PiiMatch(
                    pii_type=PiiType.ADDRESS,
                    text=m.group(0).strip(),
                    start_char=m.start(),
                    end_char=m.end(),
                    score=0.88,
                )
            )
        for m in _EN_STREET_ADDRESS_RE.finditer(text):
            matches.append(
                PiiMatch(
                    pii_type=PiiType.ADDRESS,
                    text=m.group(0).strip(),
                    start_char=m.start(),
                    end_char=m.end(),
                    score=0.90,
                )
            )
        for m in _RESIDENCE_CONTEXT_RE.finditer(text):
            phrase = m.group(1).strip()
            # Keep compact address chunk before next clause
            phrase = re.split(r"\b(?:i\s+mój|and\s+my|a\s+mój|numer|pesel|telefon|phone|email)\b", phrase, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            if len(phrase) >= 4:
                end_pos = m.start(1) + len(phrase)
                matches.append(
                    PiiMatch(
                        pii_type=PiiType.ADDRESS,
                        text=phrase,
                        start_char=m.start(1),
                        end_char=end_pos,
                        score=0.78,
                    )
                )

        # 9. Person names (introductions + known Polish/English first names + surname)
        for m in _NAME_INTRO_RE.finditer(text):
            raw_cand = m.group(1)
            parts = raw_cand.split()
            # Drop trailing non-name words (e.g. if a 3rd capitalized word starts a new clause)
            while len(parts) > 2 and parts[-1].lower() in _NON_SURNAME_WORDS:
                parts.pop()
            if (
                len(parts) >= 2
                and parts[0].lower() not in _NON_SURNAME_WORDS
                and parts[1].lower() not in _NON_SURNAME_WORDS
            ):
                candidate = " ".join(parts)
                matches.append(
                    PiiMatch(
                        pii_type=PiiType.PERSON_NAME,
                        text=candidate,
                        start_char=m.start(1),
                        end_char=m.start(1) + len(candidate),
                        score=0.88,
                    )
                )
        for m in _CAPITALIZED_PAIR_RE.finditer(text):
            first, second = m.group(1), m.group(2)
            if first.lower() in _COMMON_FIRST_NAMES and second.lower() not in _NON_SURNAME_WORDS:
                matches.append(
                    PiiMatch(
                        pii_type=PiiType.PERSON_NAME,
                        text=m.group(0),
                        start_char=m.start(),
                        end_char=m.end(),
                        score=0.84,
                    )
                )

        return matches

    def _detect_presidio(self, text: str, language: str = "pl") -> list[PiiMatch]:
        analyzer = self._get_analyzer()
        if analyzer is None:
            return []

        lang = language if language in {"pl", "en"} else "pl"
        supported = getattr(analyzer, "supported_languages", ["pl", "en"])
        if lang not in supported:
            lang = supported[0]

        try:
            results = analyzer.analyze(text=text, language=lang, score_threshold=0.4)
        except Exception as exc:
            logger.warning("Błąd Presidio analyze(%s): %s", lang, exc)
            return []

        matches: list[PiiMatch] = []
        for res in results:
            entity = res.entity_type.upper()
            span_text = text[res.start : res.end]
            ctx = text[max(0, res.start - 35) : min(len(text), res.end + 25)].lower()
            pii_type: PiiType | None = None

            if entity in {"PERSON", "PER"}:
                pii_type = PiiType.PERSON_NAME
            elif entity == "PL_PESEL":
                if validate_pesel(span_text):
                    pii_type = PiiType.PESEL
            elif entity in {"IBAN_CODE", "PL_BANK_ACCOUNT"}:
                if validate_iban_nrb(span_text):
                    pii_type = PiiType.BANK_ACCOUNT
            elif entity == "EMAIL_ADDRESS":
                pii_type = PiiType.EMAIL
            elif entity == "PHONE_NUMBER":
                if len(re.sub(r"\D", "", span_text)) >= 9:
                    pii_type = PiiType.PHONE
            elif entity == "PL_DOCUMENT_NUMBER":
                if validate_polish_id_card(span_text) or any(
                    k in ctx for k in ("dowód", "paszport", "dokument", "passport", "id")
                ):
                    pii_type = PiiType.DOCUMENT_NUMBER
            elif entity == "PL_LICENSE_PLATE":
                if any(ch.isdigit() for ch in span_text):
                    pii_type = PiiType.LICENSE_PLATE
            elif entity in {"PL_ADDRESS", "LOCATION", "LOC", "GPE"}:
                if entity == "PL_ADDRESS" or any(k in ctx for k in _ADDRESS_CONTEXT_KEYWORDS):
                    pii_type = PiiType.ADDRESS
            elif entity == "DATE_TIME":
                if any(k in ctx for k in _BIRTH_CONTEXT_KEYWORDS):
                    pii_type = PiiType.BIRTH_DATE

            if pii_type is not None:
                matches.append(
                    PiiMatch(
                        pii_type=pii_type,
                        text=span_text,
                        start_char=res.start,
                        end_char=res.end,
                        score=float(res.score),
                    )
                )

        return matches

    @staticmethod
    def _resolve_overlaps(matches: list[PiiMatch]) -> list[PiiMatch]:
        """Deduplicate and resolve overlapping PII spans deterministically."""
        if not matches:
            return []

        # Sort by highest priority, longest span, highest confidence
        ordered = sorted(
            matches,
            key=lambda m: (
                -_PII_PRIORITY.get(m.pii_type, 0),
                -(m.end_char - m.start_char),
                -m.score,
                m.start_char,
            ),
        )
        accepted: list[PiiMatch] = []
        for cand in ordered:
            overlaps = False
            for existing in accepted:
                if cand.start_char < existing.end_char and cand.end_char > existing.start_char:
                    overlaps = True
                    break
            if not overlaps:
                accepted.append(cand)

        accepted.sort(key=lambda m: (m.start_char, m.end_char))
        return accepted

    def detect_text(self, text: str, language: str = "pl") -> list[PiiMatch]:
        """Detect all PII entities in plain text (PL and/or EN)."""
        if not text or not text.strip():
            return []
        candidates = self._detect_rule_based(text)
        candidates.extend(self._detect_presidio(text, language=language))
        return self._resolve_overlaps(candidates)

    def detect_in_segment(self, segment: AsrSegment) -> list[PiiMatch]:
        """Detect PII in an ASR segment and map each entity to exact word timestamps."""
        matches = self.detect_text(segment.text, language=segment.language)
        if not matches:
            return []

        word_spans = _align_words_to_text(segment.text, segment.words)
        mapped: list[PiiMatch] = []
        for match in matches:
            overlapping = [
                ws
                for ws in word_spans
                if ws.start_char < match.end_char and ws.end_char > match.start_char
            ]
            if overlapping:
                start_ms = min(ws.word.start_ms for ws in overlapping)
                end_ms = max(ws.word.end_ms for ws in overlapping)
            else:
                # Proportional interpolation fallback
                total_len = max(1, len(segment.text))
                dur = max(1, segment.end_ms - segment.start_ms)
                start_ms = segment.start_ms + int(round(dur * match.start_char / total_len))
                end_ms = segment.start_ms + int(round(dur * match.end_char / total_len))
            mapped.append(
                PiiMatch(
                    pii_type=match.pii_type,
                    text=match.text,
                    start_char=match.start_char,
                    end_char=match.end_char,
                    score=match.score,
                    start_ms=start_ms,
                    end_ms=max(start_ms, end_ms),
                )
            )
        return mapped

    def split_segment_records(
        self,
        segment: AsrSegment,
        speaker: str,
        is_reporter: bool,
    ) -> list[SpeechSegmentRecord]:
        """
        Split an ASR segment into ordered non-overlapping `SpeechSegmentRecord`s:
        regular spoken parts (`action='keep', pii_type=None`) and detected PII spans
        (`action='beep', pii_type=...`) with exact word-level millisecond boundaries.
        """
        pii_matches = self.detect_in_segment(segment)
        if not pii_matches:
            return [
                SpeechSegmentRecord(
                    speaker=speaker,
                    start_ms=segment.start_ms,
                    end_ms=max(segment.start_ms, segment.end_ms),
                    text=segment.text.strip(),
                    pii_type=None,
                    action=SpeechAction.KEEP,
                    source=TrackSource.AUTO,
                    is_reporter=is_reporter,
                )
            ]

        word_spans = _align_words_to_text(segment.text, segment.words)
        records: list[SpeechSegmentRecord] = []
        char_cursor = 0

        def _time_for_char_range(c_start: int, c_end: int) -> tuple[int, int]:
            overlapping = [
                ws for ws in word_spans if ws.start_char < c_end and ws.end_char > c_start
            ]
            if overlapping:
                s_ms = min(ws.word.start_ms for ws in overlapping)
                e_ms = max(ws.word.end_ms for ws in overlapping)
                return s_ms, max(s_ms, e_ms)
            total_len = max(1, len(segment.text))
            dur = max(1, segment.end_ms - segment.start_ms)
            s_ms = segment.start_ms + int(round(dur * c_start / total_len))
            e_ms = segment.start_ms + int(round(dur * c_end / total_len))
            return s_ms, max(s_ms, e_ms)

        for m in pii_matches:
            if m.start_char > char_cursor:
                prefix_raw = segment.text[char_cursor : m.start_char]
                prefix = prefix_raw.strip()
                if prefix:
                    s_ms, e_ms = _time_for_char_range(char_cursor, m.start_char)
                    records.append(
                        SpeechSegmentRecord(
                            speaker=speaker,
                            start_ms=s_ms,
                            end_ms=max(s_ms, e_ms),
                            text=prefix,
                            pii_type=None,
                            action=SpeechAction.KEEP,
                            source=TrackSource.AUTO,
                            is_reporter=is_reporter,
                        )
                    )

            pii_start_ms = m.start_ms if m.start_ms is not None else segment.start_ms
            pii_end_ms = m.end_ms if m.end_ms is not None else segment.end_ms
            records.append(
                SpeechSegmentRecord(
                    speaker=speaker,
                    start_ms=pii_start_ms,
                    end_ms=max(pii_start_ms, pii_end_ms),
                    text=m.text.strip(),
                    pii_type=m.pii_type,
                    action=SpeechAction.BEEP,
                    source=TrackSource.AUTO,
                    is_reporter=is_reporter,
                )
            )
            char_cursor = m.end_char

        if char_cursor < len(segment.text):
            suffix = segment.text[char_cursor:].strip()
            if suffix:
                s_ms, e_ms = _time_for_char_range(char_cursor, len(segment.text))
                records.append(
                    SpeechSegmentRecord(
                        speaker=speaker,
                        start_ms=s_ms,
                        end_ms=max(s_ms, e_ms),
                        text=suffix,
                        pii_type=None,
                        action=SpeechAction.KEEP,
                        source=TrackSource.AUTO,
                        is_reporter=is_reporter,
                    )
                )

        return records
