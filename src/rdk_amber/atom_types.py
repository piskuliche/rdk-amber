"""Mapping between AMBER / GAFF atom types and chemical elements.

AMBER force fields (the protein/nucleic ``ff`` families) and the General
AMBER Force Field (GAFF / GAFF2) label every atom with a short *atom type*
string rather than a plain element symbol.  These strings encode hybridization
and chemical environment (e.g. ``c3`` is an sp3 carbon, ``ca`` an aromatic
carbon, ``ho`` a hydroxyl hydrogen), so the element is not always obvious from
the leading character alone.

This module provides a curated lookup table, :data:`AMBER_ATOM_TYPE_TO_ELEMENT`,
covering the GAFF/GAFF2 types and the classic AMBER ``ff`` types, together with
:func:`element_from_amber_type`, which adds a best-effort heuristic fallback for
types that are not in the table.
"""

from __future__ import annotations

from typing import Dict, Optional

__all__ = [
    "AMBER_ATOM_TYPE_TO_ELEMENT",
    "element_from_amber_type",
    "UnknownAtomTypeError",
]


class UnknownAtomTypeError(KeyError):
    """Raised when an AMBER atom type cannot be resolved to an element."""


# ---------------------------------------------------------------------------
# Curated atom-type -> element table.
#
# The table is built per element to keep it readable.  GAFF/GAFF2 types are
# lower case; classic AMBER ``ff`` protein/nucleic types are upper case; a few
# ions carry a charge suffix.  Lookups in :func:`element_from_amber_type` are
# attempted case-sensitively first and then case-insensitively, so listing the
# common casing here is enough.
# ---------------------------------------------------------------------------
_TYPES_BY_ELEMENT: Dict[str, tuple] = {
    "C": (
        # GAFF / GAFF2
        "c", "c1", "c2", "c3", "c5", "c6", "ca", "cc", "cd", "ce", "cf",
        "cg", "ch", "cp", "cq", "cs", "cu", "cv", "cx", "cy", "cz",
        # classic AMBER ff
        "C", "CA", "CB", "CC", "CD", "CG", "CI", "CK", "CM", "CN", "CO",
        "CP", "CQ", "CR", "CS", "CT", "CV", "CW", "CX", "CY", "CZ", "C*",
        "2C", "3C",
    ),
    "H": (
        "h1", "h2", "h3", "h4", "h5", "ha", "hc", "hn", "ho", "hp", "hs",
        "hw", "hx",
        "H", "HA", "HC", "H1", "H2", "H3", "H4", "H5", "HO", "HP", "HS",
        "HW", "HZ",
    ),
    "N": (
        "n", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8", "n9", "na",
        "nb", "nc", "nd", "ne", "nf", "nh", "ni", "nj", "nk", "nl", "nm",
        "nn", "no", "np", "nq", "nu", "nv", "nx", "ny", "nz", "n+",
        "N", "NA", "NB", "NC", "N2", "N3", "N*", "NT", "NY", "ND", "NL",
    ),
    "O": (
        "o", "oh", "op", "oq", "os", "ow",
        "O", "O2", "OH", "OS", "OW", "OP", "OD",
    ),
    "S": (
        "s", "s2", "s4", "s6", "sh", "sp", "sq", "ss", "sx", "sy",
        "S", "SH",
    ),
    "P": (
        "p2", "p3", "p4", "p5", "pb", "pc", "pd", "pe", "pf", "px", "py",
        "P", "P2",
    ),
    "F": ("f", "F", "F-"),
    "Cl": ("cl", "Cl", "CL", "Cl-", "IM"),
    "Br": ("br", "Br", "BR", "Br-"),
    "I": ("i", "I", "I-"),
    # Monatomic ions / metals commonly seen in AMBER mol2 / leap output.
    "Li": ("Li", "Li+", "li"),
    "Na": ("Na", "Na+", "IP", "na+"),
    "K": ("K", "K+", "k+"),
    "Rb": ("Rb", "Rb+"),
    "Cs": ("Cs", "Cs+"),
    "Mg": ("Mg", "MG", "Mg2+"),
    "Ca": ("Ca", "C0", "Ca2+"),
    "Zn": ("Zn", "ZN", "Zn2+"),
    "Fe": ("Fe", "FE"),
    "Cu": ("Cu", "CU"),
    "Mn": ("Mn",),
    "Co": ("Co",),
    "Ni": ("Ni",),
}

# Flattened, public lookup table.
AMBER_ATOM_TYPE_TO_ELEMENT: Dict[str, str] = {
    atom_type: element
    for element, atom_types in _TYPES_BY_ELEMENT.items()
    for atom_type in atom_types
}

# Case-insensitive index used as a second lookup pass.
_LOWER_INDEX: Dict[str, str] = {
    atom_type.lower(): element
    for atom_type, element in AMBER_ATOM_TYPE_TO_ELEMENT.items()
}

# Two-character elements whose symbol can appear as the start of an atom type.
# Ordered so that, e.g., a leading ``cl`` is read as chlorine before falling
# back to carbon.
_TWO_CHAR_ELEMENTS = (
    "Cl", "Br", "Na", "Mg", "Ca", "Zn", "Fe", "Cu", "Mn", "Co", "Ni",
    "Li", "Rb", "Cs",
)


def element_from_amber_type(atom_type: str, strict: bool = False) -> Optional[str]:
    """Return the element symbol for an AMBER/GAFF ``atom_type``.

    The lookup proceeds in three stages:

    1. Exact, case-sensitive match against :data:`AMBER_ATOM_TYPE_TO_ELEMENT`.
    2. Case-insensitive match against the same table.
    3. A heuristic fallback: strip trailing digits/sign characters and match the
       remaining prefix against known two- and one-character element symbols.

    Parameters
    ----------
    atom_type:
        The AMBER or GAFF atom type string (e.g. ``"c3"``, ``"CA"``, ``"ho"``).
    strict:
        If ``True``, raise :class:`UnknownAtomTypeError` when the type cannot be
        resolved instead of returning ``None``.

    Returns
    -------
    str or None
        The element symbol (e.g. ``"C"``), or ``None`` if unresolved and
        ``strict`` is ``False``.

    Raises
    ------
    UnknownAtomTypeError
        If ``strict`` is ``True`` and the atom type cannot be resolved.
    """
    if atom_type is None:
        raise TypeError("atom_type must be a string, not None")

    key = atom_type.strip()
    if not key:
        if strict:
            raise UnknownAtomTypeError("empty atom type")
        return None

    # Stage 1: exact match.
    element = AMBER_ATOM_TYPE_TO_ELEMENT.get(key)
    if element is not None:
        return element

    # Stage 2: case-insensitive match.
    element = _LOWER_INDEX.get(key.lower())
    if element is not None:
        return element

    # Stage 3: heuristic prefix match.
    element = _heuristic_element(key)
    if element is not None:
        return element

    if strict:
        raise UnknownAtomTypeError(f"could not map AMBER atom type {atom_type!r} to an element")
    return None


def _heuristic_element(atom_type: str) -> Optional[str]:
    """Guess an element from an unknown atom type by inspecting its prefix."""
    # Drop trailing digits and charge/special characters used by GAFF/AMBER.
    prefix = atom_type.lstrip("0123456789")
    prefix = prefix.rstrip("0123456789+-*'")
    if not prefix:
        return None

    # Two-character element symbols (e.g. "cl" -> Cl) take priority so that
    # halogens and metals are not misread as their first letter.
    head2 = prefix[:2].capitalize()
    if head2 in _TWO_CHAR_ELEMENTS:
        return head2

    head1 = prefix[0].upper()
    if head1 in {"C", "H", "N", "O", "S", "P", "F", "I", "B", "K"}:
        return head1

    return None
