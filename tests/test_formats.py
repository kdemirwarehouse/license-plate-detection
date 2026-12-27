import pytest

from platelens.formats import format_plate, normalize


def test_normalize_strips_separators_and_handles_dotless_i():
    assert normalize(" 34-klc 617.") == "34KLC617"
    assert normalize("34 ı 1234") == "34I1234"


@pytest.mark.parametrize(
    ("text", "country", "display"),
    [
        ("34KLC617", "TR", "34 KLC 617"),
        ("34LZ7812", "TR", "34 LZ 7812"),
        ("06A1234", "TR", "06 A 1234"),
        ("AB562KQ", "F", "AB-562-KQ"),
        ("4821LMF", "E", "4821 LMF"),
        ("V483KT", "NL", "V-483-KT"),
        ("12ABCD", "NL", "12-AB-CD"),
        ("WA4821K", "PL", "WA 4821K"),
        ("AJ42QN", "P", "AJ 42 QN"),
        ("COEPP66H", "D", "COEPP 66H"),
    ],
)
def test_valid_plates_are_formatted(text, country, display):
    plate = format_plate(text, country)
    assert plate.valid is True
    assert plate.display == display
    assert plate.text == text


@pytest.mark.parametrize("text", ["82ABC123", "00ABC123", "34QWX123", "34A12", "34ABC1234"])
def test_turkish_rules_reject_illegal_plates(text):
    assert format_plate(text, "TR").valid is False


@pytest.mark.parametrize(
    ("raw", "fixed"), [("3AKLC617", None), ("O6DM4084", "06DM4084"), ("34KLCB17", "34KLC817")]
)
def test_turkish_repair_only_when_unambiguous(raw, fixed):
    plate = format_plate(raw, "TR")
    assert plate.text == (fixed or raw)
    assert plate.valid is (fixed is not None)


def test_unknown_country_is_not_judged():
    plate = format_plate("T742981C", "USA")
    assert plate.valid is None
    assert plate.display == "T742981C"


def test_empty_text():
    assert format_plate(" - ", "TR").text == ""


@pytest.mark.parametrize(("text", "display"), [("44FT79", "44 FT 79"), ("34PG77", "34 PG 77")])
def test_turkish_plates_with_two_letters_and_two_digits(text, display):
    plate = format_plate(text, "TR")
    assert (plate.display, plate.valid) == (display, True)
