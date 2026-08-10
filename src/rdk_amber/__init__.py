"""rdk-amber: AMBER/GAFF atom types <-> elements, and AMBER mol2 -> RDKit.

Quick start
-----------
>>> from rdk_amber import element_from_amber_type, load_amber_mol2
>>> element_from_amber_type("c3")
'C'
>>> mol = load_amber_mol2("ligand.mol2")        # doctest: +SKIP
"""

from __future__ import annotations

from .atom_types import (
    AMBER_ATOM_TYPE_TO_ELEMENT,
    UnknownAtomTypeError,
    element_from_amber_type,
)
from .mol2 import (
    AmberChargeWarning,
    AmberMol2Loader,
    AmberMol2ParseError,
    assign_formal_charges_from_partial,
    load_amber_mol2,
)

__version__ = "0.1.0"

__all__ = [
    "AMBER_ATOM_TYPE_TO_ELEMENT",
    "element_from_amber_type",
    "UnknownAtomTypeError",
    "AmberMol2Loader",
    "AmberMol2ParseError",
    "AmberChargeWarning",
    "assign_formal_charges_from_partial",
    "load_amber_mol2",
    "__version__",
]
