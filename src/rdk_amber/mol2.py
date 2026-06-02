"""Load AMBER-style Tripos mol2 files into RDKit.

RDKit's own mol2 reader (:func:`rdkit.Chem.MolFromMol2File`) expects the atom
type column to contain *SYBYL* atom types (e.g. ``C.3``, ``N.ar``).  Files
produced by AmberTools (``antechamber``, ``tleap``, ``parmchk``) instead place
GAFF/AMBER atom types there (e.g. ``c3``, ``na``), which RDKit cannot interpret,
so it either fails or assigns the wrong elements.

:class:`AmberMol2Loader` parses such files directly, resolving the element of
each atom through :func:`rdk_amber.atom_types.element_from_amber_type`, and
builds an :class:`rdkit.Chem.Mol` with 3D coordinates, bond orders, and the
original AMBER atom types / partial charges preserved as atom properties.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from rdkit import Chem
from rdkit.Chem import RWMol
from rdkit.Geometry import Point3D

from .atom_types import element_from_amber_type

__all__ = ["AmberMol2Loader", "AmberMol2ParseError", "load_amber_mol2"]


class AmberMol2ParseError(ValueError):
    """Raised when a mol2 file cannot be parsed or built into a molecule."""


# Tripos bond type -> RDKit bond type.  Amide ("am") and dummy/undefined bonds
# are treated as single; aromatic ("ar") bonds are handled specially so the
# bonded atoms can also be flagged aromatic for kekulization.
_BOND_TYPES = {
    "1": Chem.BondType.SINGLE,
    "2": Chem.BondType.DOUBLE,
    "3": Chem.BondType.TRIPLE,
    "am": Chem.BondType.SINGLE,
    "ar": Chem.BondType.AROMATIC,
    "du": Chem.BondType.SINGLE,
    "un": Chem.BondType.UNSPECIFIED,
}


class _Atom:
    __slots__ = ("name", "x", "y", "z", "amber_type", "subst_id", "subst_name", "charge")

    def __init__(self, name, x, y, z, amber_type, subst_id, subst_name, charge):
        self.name = name
        self.x = x
        self.y = y
        self.z = z
        self.amber_type = amber_type
        self.subst_id = subst_id
        self.subst_name = subst_name
        self.charge = charge


class _MoleculeBlock:
    """Parsed contents of a single ``@<TRIPOS>MOLECULE`` record."""

    def __init__(self, name: str):
        self.name = name
        self.atoms: List[_Atom] = []
        # (atom_idx_a, atom_idx_b, tripos_bond_type); indices are 0-based.
        self.bonds: List[tuple] = []


class AmberMol2Loader:
    """Parse an AMBER-style mol2 source and build RDKit molecules.

    Parameters
    ----------
    text:
        The full contents of a mol2 file.  Use :meth:`from_file` to read from a
        path or :meth:`from_string` for symmetry.

    Notes
    -----
    A single mol2 file may contain several ``@<TRIPOS>MOLECULE`` records.  All
    of them are parsed; :meth:`to_rdkit` returns the first by default and
    :meth:`to_rdkit_all` returns every molecule.
    """

    def __init__(self, text: str):
        self._blocks: List[_MoleculeBlock] = _parse_blocks(text)
        if not self._blocks:
            raise AmberMol2ParseError("no @<TRIPOS>MOLECULE record found in input")

    # -- constructors -------------------------------------------------------
    @classmethod
    def from_file(cls, path) -> "AmberMol2Loader":
        """Build a loader from a mol2 file path."""
        with open(path, "r") as handle:
            return cls(handle.read())

    @classmethod
    def from_string(cls, text: str) -> "AmberMol2Loader":
        """Build a loader from the text of a mol2 file."""
        return cls(text)

    # -- introspection ------------------------------------------------------
    @property
    def num_molecules(self) -> int:
        """Number of ``@<TRIPOS>MOLECULE`` records found."""
        return len(self._blocks)

    @property
    def names(self) -> List[str]:
        """The names of the parsed molecule records, in file order."""
        return [block.name for block in self._blocks]

    # -- building -----------------------------------------------------------
    def to_rdkit(
        self,
        index: int = 0,
        sanitize: bool = True,
        remove_hs: bool = False,
        strict_types: bool = False,
    ) -> Chem.Mol:
        """Build a single :class:`rdkit.Chem.Mol`.

        Parameters
        ----------
        index:
            Which molecule record to build (0-based).
        sanitize:
            Run :func:`rdkit.Chem.SanitizeMol` on the result.  If sanitization
            fails (common for unusual valences in force-field files), an
            :class:`AmberMol2ParseError` is raised; pass ``sanitize=False`` to
            obtain the unsanitized molecule instead.
        remove_hs:
            Remove explicit hydrogens after building (implies ``sanitize``).
        strict_types:
            If ``True``, raise when an AMBER atom type cannot be mapped to an
            element instead of leaving the atom as a placeholder.
        """
        try:
            block = self._blocks[index]
        except IndexError as exc:
            raise IndexError(
                f"molecule index {index} out of range (have {len(self._blocks)})"
            ) from exc
        return _build_mol(block, sanitize=sanitize, remove_hs=remove_hs, strict_types=strict_types)

    def to_rdkit_all(
        self,
        sanitize: bool = True,
        remove_hs: bool = False,
        strict_types: bool = False,
    ) -> List[Chem.Mol]:
        """Build every molecule record into a list of :class:`rdkit.Chem.Mol`."""
        return [
            _build_mol(block, sanitize=sanitize, remove_hs=remove_hs, strict_types=strict_types)
            for block in self._blocks
        ]


def load_amber_mol2(
    path,
    index: int = 0,
    sanitize: bool = True,
    remove_hs: bool = False,
    strict_types: bool = False,
) -> Chem.Mol:
    """Convenience wrapper: load an AMBER mol2 file and return one RDKit ``Mol``.

    See :meth:`AmberMol2Loader.to_rdkit` for the keyword arguments.
    """
    return AmberMol2Loader.from_file(path).to_rdkit(
        index=index, sanitize=sanitize, remove_hs=remove_hs, strict_types=strict_types
    )


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def _parse_blocks(text: str) -> List[_MoleculeBlock]:
    blocks: List[_MoleculeBlock] = []
    current: Optional[_MoleculeBlock] = None
    section: Optional[str] = None
    # Counter used to read the molecule-name line that follows @<TRIPOS>MOLECULE.
    molecule_header_line = 0

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\n")
        stripped = line.strip()

        if stripped.startswith("@<TRIPOS>"):
            section = stripped[len("@<TRIPOS>"):].upper()
            if section == "MOLECULE":
                current = _MoleculeBlock(name="")
                blocks.append(current)
                molecule_header_line = 0
            continue

        if section is None or current is None:
            continue

        if section == "MOLECULE":
            molecule_header_line += 1
            # The first non-blank line of the MOLECULE record is the name.
            if molecule_header_line == 1:
                current.name = stripped
            continue

        if not stripped or stripped.startswith("#"):
            continue

        if section == "ATOM":
            current.atoms.append(_parse_atom_line(stripped))
        elif section == "BOND":
            bond = _parse_bond_line(stripped)
            if bond is not None:
                current.bonds.append(bond)
        # Other sections (SUBSTRUCTURE, etc.) are ignored.

    return blocks


def _parse_atom_line(line: str) -> _Atom:
    fields = line.split()
    if len(fields) < 6:
        raise AmberMol2ParseError(f"malformed ATOM line: {line!r}")
    try:
        x, y, z = float(fields[2]), float(fields[3]), float(fields[4])
    except ValueError as exc:
        raise AmberMol2ParseError(f"bad coordinates in ATOM line: {line!r}") from exc

    name = fields[1]
    amber_type = fields[5]
    subst_id = fields[6] if len(fields) > 6 else ""
    subst_name = fields[7] if len(fields) > 7 else ""
    charge = None
    if len(fields) > 8:
        try:
            charge = float(fields[8])
        except ValueError:
            charge = None
    return _Atom(name, x, y, z, amber_type, subst_id, subst_name, charge)


def _parse_bond_line(line: str) -> Optional[tuple]:
    fields = line.split()
    if len(fields) < 4:
        return None
    try:
        a = int(fields[1]) - 1
        b = int(fields[2]) - 1
    except ValueError as exc:
        raise AmberMol2ParseError(f"malformed BOND line: {line!r}") from exc
    return (a, b, fields[3].lower())


def _build_mol(
    block: _MoleculeBlock,
    sanitize: bool,
    remove_hs: bool,
    strict_types: bool,
) -> Chem.Mol:
    rwmol = RWMol()
    n = len(block.atoms)
    conformer = Chem.Conformer(n)

    for i, atom in enumerate(block.atoms):
        element = element_from_amber_type(atom.amber_type, strict=strict_types)
        rd_atom = Chem.Atom(element) if element else Chem.Atom(0)
        rd_atom.SetProp("_TriposAtomName", atom.name)
        rd_atom.SetProp("_AmberAtomType", atom.amber_type)
        if atom.subst_name:
            rd_atom.SetProp("_TriposResidueName", atom.subst_name)
        if atom.charge is not None:
            rd_atom.SetDoubleProp("_TriposPartialCharge", atom.charge)
        idx = rwmol.AddAtom(rd_atom)
        conformer.SetAtomPosition(idx, Point3D(atom.x, atom.y, atom.z))

    aromatic_atoms = set()
    for a, b, btype in block.bonds:
        if not (0 <= a < n and 0 <= b < n):
            raise AmberMol2ParseError(
                f"bond references out-of-range atom index ({a + 1}, {b + 1})"
            )
        rd_bond_type = _BOND_TYPES.get(btype, Chem.BondType.SINGLE)
        rwmol.AddBond(a, b, rd_bond_type)
        if rd_bond_type == Chem.BondType.AROMATIC:
            bond = rwmol.GetBondBetweenAtoms(a, b)
            bond.SetIsAromatic(True)
            aromatic_atoms.update((a, b))

    for idx in aromatic_atoms:
        rwmol.GetAtomWithIdx(idx).SetIsAromatic(True)

    mol = rwmol.GetMol()
    mol.AddConformer(conformer, assignId=True)
    if block.name:
        mol.SetProp("_Name", block.name)

    if sanitize or remove_hs:
        try:
            Chem.SanitizeMol(mol)
        except Exception as exc:  # noqa: BLE001 - surface RDKit's message
            raise AmberMol2ParseError(
                f"RDKit failed to sanitize molecule {block.name!r}: {exc}. "
                "Pass sanitize=False to build the molecule without sanitization."
            ) from exc

    if remove_hs:
        mol = Chem.RemoveHs(mol)

    return mol
