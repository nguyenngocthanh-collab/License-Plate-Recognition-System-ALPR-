from src.core.metrics import (
    character_accuracy,
    is_sequence_match,
    levenshtein_distance,
    normalize_plate_text,
)


def test_normalize_plate_text():
    assert normalize_plate_text("17-ae 017.89") == "17AE01789"
    assert normalize_plate_text(None) == ""


def test_levenshtein_distance_and_accuracy():
    assert levenshtein_distance("30A56789", "30A56789") == 0
    assert levenshtein_distance("30B56789", "30A56789") == 1
    assert character_accuracy("30A56789", "30A-567.89") == 100.0
    assert character_accuracy("30B56789", "30A56789") == 87.5
    assert is_sequence_match("30a-567.89", "30A56789") is True
    assert is_sequence_match("30B56789", "30A56789") is False
