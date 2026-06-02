import pytest

from rdk_amber.atom_types import (
    AMBER_ATOM_TYPE_TO_ELEMENT,
    UnknownAtomTypeError,
    element_from_amber_type,
)


@pytest.mark.parametrize(
    "atom_type,element",
    [
        ("c3", "C"),
        ("ca", "C"),
        ("CT", "C"),
        ("C*", "C"),
        ("ho", "H"),
        ("ha", "H"),
        ("HW", "H"),
        ("n", "N"),
        ("na", "N"),
        ("N*", "N"),
        ("oh", "O"),
        ("OW", "O"),
        ("ss", "S"),
        ("p5", "P"),
        ("f", "F"),
        ("cl", "Cl"),
        ("br", "Br"),
        ("i", "I"),
        ("Na+", "Na"),
        ("Zn", "Zn"),
    ],
)
def test_known_types(atom_type, element):
    assert element_from_amber_type(atom_type) == element


def test_case_insensitive_fallback():
    # "CL" is not the canonical key but resolves via the lower-case index.
    assert element_from_amber_type("CL") == "Cl"


def test_heuristic_unknown_carbon():
    # Not in the table, but the prefix heuristic recovers the element.
    assert element_from_amber_type("c99") == "C"


def test_unknown_returns_none():
    assert element_from_amber_type("Xx") is None


def test_strict_raises():
    with pytest.raises(UnknownAtomTypeError):
        element_from_amber_type("Xx", strict=True)


def test_empty():
    assert element_from_amber_type("   ") is None


def test_table_is_consistent():
    # Every value is a plausible element symbol (1-2 chars, leading capital).
    for atom_type, element in AMBER_ATOM_TYPE_TO_ELEMENT.items():
        assert 1 <= len(element) <= 2
        assert element[0].isupper()
