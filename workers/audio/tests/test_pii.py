"""Unit tests for PII detection across all 9 PiiType categories, PESEL checksum, NRB/IBAN mod-97, and timestamp mapping."""

from __future__ import annotations

from shared.enums import PiiType, SpeechAction

from audio_worker.pii import (
    PESEL_WEIGHTS,
    PiiDetector,
    validate_iban_nrb,
    validate_pesel,
    validate_polish_id_card,
)
from audio_worker.types import AsrSegment, WordTimestamp


def _make_valid_pesel(first_10: str) -> str:
    assert len(first_10) == 10 and first_10.isdigit()
    total = sum(int(d) * w for d, w in zip(first_10, PESEL_WEIGHTS))
    check = (10 - (total % 10)) % 10
    return f"{first_10}{check}"


def test_pesel_checksum_valid_and_formatted() -> None:
    p1990 = _make_valid_pesel("9001011234")  # 1990-01-01
    p2000_leap = _make_valid_pesel("0022295678")  # 2000-02-29 (leap year)
    assert validate_pesel(p1990) is True
    assert validate_pesel(p2000_leap) is True

    # Formatted with spaces, hyphens, dots
    assert validate_pesel(f"{p1990[:6]} {p1990[6:]}") is True
    assert validate_pesel(f"{p1990[:2]}-{p1990[2:4]}-{p1990[4:6]}-{p1990[6:]}") is True
    assert validate_pesel(" ".join(p1990)) is True

    # Corrupted check digit MUST fail
    bad_check = p1990[:10] + str((int(p1990[10]) + 1) % 10)
    assert validate_pesel(bad_check) is False

    # Impossible dates MUST fail even if checksum matches
    bad_month = _make_valid_pesel("9013011234")  # month 13
    bad_day = _make_valid_pesel("9902291234")  # 1999-02-29 (not leap year)
    assert validate_pesel(bad_month) is False
    assert validate_pesel(bad_day) is False

    # Wrong length MUST fail
    assert validate_pesel("9001011234") is False
    assert validate_pesel(p1990 + "0") is False


def test_iban_and_nrb_mod97_validation() -> None:
    # Real valid Polish NRB & IBAN examples (ISO 7064 mod 97 == 1)
    valid_nrb = "61 1090 1014 0000 0712 1981 2874"
    valid_pl_iban = "PL61 1090 1014 0000 0712 1981 2874"
    valid_de_iban = "DE89 3704 0044 0532 0130 00"

    assert validate_iban_nrb(valid_nrb) is True
    assert validate_iban_nrb(valid_nrb.replace(" ", "")) is True
    assert validate_iban_nrb(valid_pl_iban) is True
    assert validate_iban_nrb(valid_pl_iban.replace(" ", "-")) is True
    assert validate_iban_nrb(valid_de_iban) is True

    # Single digit altered -> mod 97 != 1 -> rejected
    assert validate_iban_nrb("61 1090 1014 0000 0712 1981 2875") is False
    assert validate_iban_nrb("PL62 1090 1014 0000 0712 1981 2874") is False
    assert validate_iban_nrb("12345") is False


def test_polish_id_card_checksum() -> None:
    # Construct valid Polish dowód osobisty: ABA + check + 5 digits
    # A=10, B=11, A=10 -> 10*7 + 11*3 + 10*1 = 113; digits 00001 -> 1*3 = 3 -> sum=116 -> check=6
    assert validate_polish_id_card("ABA600001") is True
    assert validate_polish_id_card("ABA 600001") is True
    assert validate_polish_id_card("ABA700001") is False


def test_all_nine_pii_categories_detected() -> None:
    detector = PiiDetector(use_presidio=False)
    valid_pesel = _make_valid_pesel("8505151234")
    spaced_pesel = f"{valid_pesel[:6]} {valid_pesel[6:]}"

    transcript = (
        f"Nazywam się Jan Kowalski, mój numer PESEL to {spaced_pesel}. "
        "Mieszkam przy ul. Marszałkowska 14/5, 00-001 Warszawa. "
        "Mój telefon to +48 600 123 456, a e-mail jan.kowalski@example.pl. "
        "Numer dowodu osobistego ABA 600001, konto bankowe PL61 1090 1014 0000 0712 1981 2874. "
        "Jeżdżę autem o rejestracji KR 12345. "
        "Data urodzenia: 15 maja 1985."
    )

    matches = detector.detect_text(transcript, language="pl")
    found_types = {m.pii_type for m in matches}

    expected_all_9 = {
        PiiType.PERSON_NAME,
        PiiType.PESEL,
        PiiType.ADDRESS,
        PiiType.PHONE,
        PiiType.EMAIL,
        PiiType.DOCUMENT_NUMBER,
        PiiType.BANK_ACCOUNT,
        PiiType.LICENSE_PLATE,
        PiiType.BIRTH_DATE,
    }
    assert expected_all_9.issubset(found_types), f"Brakujące kategorie PII: {expected_all_9 - found_types}"


def test_english_pii_and_spoken_forms() -> None:
    detector = PiiDetector(use_presidio=False)
    text_en = (
        "My name is John Smith, I live at 123 Main Street, born on May 15, 1985. "
        "Contact me at john dot smith at example dot com or +1 555 234 5678."
    )
    matches = detector.detect_text(text_en, language="en")
    types = {m.pii_type for m in matches}
    assert PiiType.PERSON_NAME in types
    assert PiiType.ADDRESS in types
    assert PiiType.BIRTH_DATE in types
    assert PiiType.EMAIL in types
    assert PiiType.PHONE in types


def test_spoken_polish_pesel_detected() -> None:
    detector = PiiDetector(use_presidio=False)
    p = _make_valid_pesel("9001011234")
    digit_words = {
        "0": "zero", "1": "jeden", "2": "dwa", "3": "trzy", "4": "cztery",
        "5": "pięć", "6": "sześć", "7": "siedem", "8": "osiem", "9": "dziewięć",
    }
    spoken = " ".join(digit_words[d] for d in p)
    matches = detector.detect_text(f"Mój PESEL to {spoken} i tyle.", language="pl")
    assert any(m.pii_type == PiiType.PESEL for m in matches)


def test_word_timestamp_mapping_and_segment_splitting() -> None:
    detector = PiiDetector(use_presidio=False)
    valid_pesel = _make_valid_pesel("9203105432")
    words = [
        WordTimestamp("Nazywam", 0, 300),
        WordTimestamp("się", 310, 450),
        WordTimestamp("Anna", 500, 750),
        WordTimestamp("Nowak", 760, 1100),
        WordTimestamp("PESEL", 1200, 1500),
        WordTimestamp(valid_pesel, 1550, 2400),
        WordTimestamp("dziękuję", 2500, 2900),
    ]
    segment = AsrSegment(
        text=" ".join(w.word for w in words),
        start_ms=0,
        end_ms=2900,
        language="pl",
        words=words,
    )

    records = detector.split_segment_records(segment, speaker="Osoba 1", is_reporter=False)
    beep_recs = [r for r in records if r.action == SpeechAction.BEEP]
    keep_recs = [r for r in records if r.action == SpeechAction.KEEP]

    assert len(beep_recs) == 2
    assert beep_recs[0].pii_type == PiiType.PERSON_NAME
    assert beep_recs[0].start_ms == 500
    assert beep_recs[0].end_ms == 1100

    assert beep_recs[1].pii_type == PiiType.PESEL
    assert beep_recs[1].start_ms == 1550
    assert beep_recs[1].end_ms == 2400

    assert len(keep_recs) == 3
    assert all(r.speaker == "Osoba 1" and not r.is_reporter for r in records)


def test_spoken_phone_hundreds_extended_birthdate_and_spoken_plates() -> None:
    detector = PiiDetector(use_presidio=False)

    # Phone spoken with hundreds ("dwieście", "pięćset") and context keyword
    phone_txt = "Mój numer telefonu to pięćset jeden dwieście trzydzieści cztery pięćset sześćdziesiąt siedem."
    phone_matches = detector.detect_text(phone_txt, language="pl")
    assert any(m.pii_type == PiiType.PHONE for m in phone_matches)

    # Phone spoken with hundreds without context keyword
    bare_phone = "Zadzwoń pod sześćset dwanaście trzysta czterdzieści pięć sto osiemdziesiąt dziewięć."
    assert any(m.pii_type == PiiType.PHONE for m in detector.detect_text(bare_phone, language="pl"))

    # Extended birth date context + spoken year
    bday_txt = "Przyszedłem na świat piętnastego maja tysiąc dziewięćset dziewięćdziesiątego roku w Krakowie."
    bday_matches = detector.detect_text(bday_txt, language="pl")
    assert any(m.pii_type == PiiType.BIRTH_DATE for m in bday_matches)

    bday_txt2 = "Rok urodzenia 19 05 1988 oraz urodziny: 19 maja 1988."
    assert any(m.pii_type == PiiType.BIRTH_DATE for m in detector.detect_text(bday_txt2, language="pl"))

    # Spoken license plate with phonetic letters & spoken numbers
    plate_txt1 = "Samochód ma tablice rejestracyjne wu a jeden dwa trzy cztery pięć."
    assert any(m.pii_type == PiiType.LICENSE_PLATE for m in detector.detect_text(plate_txt1, language="pl"))

    plate_txt2 = "Rejestracja KR sto dwadzieścia trzy cztery pięć."
    assert any(m.pii_type == PiiType.LICENSE_PLATE for m in detector.detect_text(plate_txt2, language="pl"))
