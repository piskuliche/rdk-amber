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

The format has no formal-charge column, so charges are recovered from the
partial charges instead -- see :func:`assign_formal_charges_from_partial`.
Without that step a protonated amine is unreadable and a carboxylate is
silently read back as the neutral acid.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem import RWMol
from rdkit.Geometry import Point3D

from .atom_types import element_from_amber_type

__all__ = [
    "AmberMol2Loader",
    "AmberMol2ParseError",
    "AmberChargeWarning",
    "assign_formal_charges_from_partial",
    "load_amber_mol2",
]


class AmberMol2ParseError(ValueError):
    """Raised when a mol2 file cannot be parsed or built into a molecule."""


class AmberChargeWarning(UserWarning):
    """Warned when formal charges cannot be reconciled with the partial charges."""


# Property names used to carry mol2 data onto the RDKit objects.
_PARTIAL_CHARGE_PROP = "_TriposPartialCharge"
# What was actually placed on the atoms, vs. what the partial charges asked for.
# These differ only when the file's bond orders and partial charges disagree;
# comparing them lets a caller reject such a structure without parsing warnings.
_NET_CHARGE_PROP = "_AmberNetCharge"
_EXPECTED_NET_CHARGE_PROP = "_AmberNetChargeFromPartial"

# Elements permitted to *receive* an inferred charge.  These only filter
# candidates -- the amount of charge always comes from the partial-charge sum,
# and for cations the location comes from RDKit's own valence model.
#
# Cations: elements whose allowed valence rises when they carry a positive
# charge (ammonium/phosphonium/oxonium/sulfonium).  Adding +1 to, say, an
# over-valent carbon would not make it valid, so carbon is deliberately absent.
_CATION_ELEMENTS = frozenset({"N", "P", "O", "S"})
# Anions: terminal atoms that lose a proton in the common acidic groups
# (carboxylate, phosphate, sulfonate, thiolate).
_ANION_ELEMENTS = frozenset({"O", "S"})

# How far the per-fragment partial-charge sum may drift from a whole number
# before we stop trusting it.  antechamber/RESP charges are written to 4-6
# decimals, so rounding drift across a few hundred atoms stays well under this.
_CHARGE_TOLERANCE = 0.1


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
        assign_charges: bool = True,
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
        assign_charges:
            Recover formal charges from the partial-charge column before
            sanitizing -- see :func:`assign_formal_charges_from_partial`.
            Without this, charged ligands either fail to sanitize (cations) or
            are silently read as their neutral form (anions).
        """
        try:
            block = self._blocks[index]
        except IndexError as exc:
            raise IndexError(
                f"molecule index {index} out of range (have {len(self._blocks)})"
            ) from exc
        return _build_mol(
            block,
            sanitize=sanitize,
            remove_hs=remove_hs,
            strict_types=strict_types,
            assign_charges=assign_charges,
        )

    def to_rdkit_all(
        self,
        sanitize: bool = True,
        remove_hs: bool = False,
        strict_types: bool = False,
        assign_charges: bool = True,
    ) -> List[Chem.Mol]:
        """Build every molecule record into a list of :class:`rdkit.Chem.Mol`."""
        return [
            _build_mol(
                block,
                sanitize=sanitize,
                remove_hs=remove_hs,
                strict_types=strict_types,
                assign_charges=assign_charges,
            )
            for block in self._blocks
        ]


def load_amber_mol2(
    path,
    index: int = 0,
    sanitize: bool = True,
    remove_hs: bool = False,
    strict_types: bool = False,
    assign_charges: bool = True,
) -> Chem.Mol:
    """Convenience wrapper: load an AMBER mol2 file and return one RDKit ``Mol``.

    See :meth:`AmberMol2Loader.to_rdkit` for the keyword arguments.
    """
    return AmberMol2Loader.from_file(path).to_rdkit(
        index=index,
        sanitize=sanitize,
        remove_hs=remove_hs,
        strict_types=strict_types,
        assign_charges=assign_charges,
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


# ---------------------------------------------------------------------------
# Formal charges
# ---------------------------------------------------------------------------
def _fragment_charge(mol: Chem.Mol, frag: Sequence[int]) -> Tuple[float, bool]:
    """Sum the mol2 partial charges over one connected fragment.

    Returns ``(sum, complete)``; ``complete`` is ``False`` when any atom in the
    fragment lacked a charge column, in which case the sum means nothing.
    """
    total = 0.0
    for idx in frag:
        atom = mol.GetAtomWithIdx(idx)
        if not atom.HasProp(_PARTIAL_CHARGE_PROP):
            return 0.0, False
        total += atom.GetDoubleProp(_PARTIAL_CHARGE_PROP)
    return total, True


def _charge_atom(atom: Chem.Atom, charge: int) -> None:
    """Apply a formal charge and pin the hydrogen count.

    AMBER mol2 files carry every hydrogen explicitly, so an atom that has just
    been given a charge must not pick up implicit ones to "fill" its valence.
    """
    atom.SetFormalCharge(charge)
    atom.SetNoImplicit(True)


def _place_positive(mol: Chem.Mol, frag: Sequence[int]) -> int:
    """Charge every over-valent atom in a fragment ``+1``; return how many.

    The sites come from :func:`rdkit.Chem.DetectChemistryProblems`, i.e. RDKit's
    own valence model rather than a hand-maintained valence table: an sp3
    nitrogen with four bonds is exactly the atom it complains about.  Re-run
    after each assignment because fixing one atom can reveal the next.

    These charges are *forced* -- the molecule is not a valid structure without
    them -- so they are placed regardless of the fragment's net charge, and a
    zwitterion then gets its negatives placed on top by the caller.  Each atom
    is charged at most once, which also bounds the loop.
    """
    frag_set = set(frag)
    charged: set = set()
    while True:
        candidates = [
            problem.GetAtomIdx()
            for problem in Chem.DetectChemistryProblems(mol)
            if problem.GetType() == "AtomValenceException"
            and problem.GetAtomIdx() in frag_set
            and problem.GetAtomIdx() not in charged
            and mol.GetAtomWithIdx(problem.GetAtomIdx()).GetSymbol() in _CATION_ELEMENTS
        ]
        if not candidates:
            return len(charged)
        atom = mol.GetAtomWithIdx(candidates[0])
        _charge_atom(atom, atom.GetFormalCharge() + 1)
        charged.add(candidates[0])


def _place_negative(mol: Chem.Mol, frag: Sequence[int], count: int) -> int:
    """Put ``count`` negative charges on the deprotonated sites of a fragment.

    A deprotonated acid oxygen is *not* a valence error -- RDKit happily reads a
    singly-bonded O as a neutral hydroxyl and quietly adds an implicit H -- so
    unlike the cation case there is nothing to detect.  Candidates are terminal
    O/S, preferring those on an oxo acid (carboxylate, phosphate, sulfonate) and
    then the most negative partial charge.
    """
    candidates = []
    for idx in frag:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetFormalCharge() != 0 or atom.GetSymbol() not in _ANION_ELEMENTS:
            continue
        bonds = list(atom.GetBonds())
        if len(bonds) != 1 or bonds[0].GetBondType() != Chem.BondType.SINGLE:
            continue
        neighbor = bonds[0].GetOtherAtom(atom)
        oxo = any(
            bond.GetBondType() == Chem.BondType.DOUBLE
            and bond.GetOtherAtom(neighbor).GetSymbol() in _ANION_ELEMENTS
            for bond in neighbor.GetBonds()
        )
        partial = (
            atom.GetDoubleProp(_PARTIAL_CHARGE_PROP)
            if atom.HasProp(_PARTIAL_CHARGE_PROP)
            else 0.0
        )
        # Ascending sort: oxo acids first, then most negative partial charge.
        candidates.append((0 if oxo else 1, partial, idx))

    candidates.sort()
    for _, _, idx in candidates[:count]:
        _charge_atom(mol.GetAtomWithIdx(idx), -1)
    return min(count, len(candidates))


def assign_formal_charges_from_partial(
    mol: Chem.Mol, tolerance: float = _CHARGE_TOLERANCE
) -> int:
    """Derive formal charges from the mol2 partial charges, in place.

    The Tripos mol2 format has no formal-charge column, so a protonated amine
    and a neutral one look identical in the connection table -- which makes
    RDKit reject the former (``Explicit valence for atom # N, 4, is greater
    than permitted``) and silently neutralise the latter's anionic counterparts.
    What the format *does* record is a partial charge per atom, and for a
    force-field-ready structure those sum to the net charge.  That sum is the
    authority for **how much** charge to place; the sites are then chosen as
    described in :func:`_place_positive` and :func:`_place_negative`.

    The sum is taken per connected fragment, so a salt with a counterion gets
    each component charged separately rather than one lump on the wrong piece.
    Within a fragment, over-valent atoms are charged first and unconditionally
    (they are invalid structures otherwise) and anions are then placed to
    balance down to the net, so zwitterions come out with both.

    Parameters
    ----------
    mol:
        Molecule to modify.  Needs the ``_TriposPartialCharge`` atom property
        that :class:`AmberMol2Loader` attaches; a molecule from elsewhere is
        left untouched.
    tolerance:
        How far a fragment's partial-charge sum may sit from a whole number
        before it is treated as unreliable and skipped.

    Returns
    -------
    int
        The total formal charge actually placed, also stored on the molecule as
        the ``_AmberNetCharge`` property.  The charge the partial charges asked
        for is stored alongside it as ``_AmberNetChargeFromPartial``; the two
        differ only for a file whose bond orders and partial charges disagree,
        so comparing them is a cheap integrity check on the input.

    Warns
    -----
    AmberChargeWarning
        If a fragment's charges do not sum near a whole number, or if the
        required charge could not be placed on any atom.
    """
    placed_total = 0
    expected_total = 0
    for frag in Chem.GetMolFrags(mol):
        raw, complete = _fragment_charge(mol, frag)
        if not complete:
            continue
        net = int(round(raw))
        if abs(raw - net) > tolerance:
            warnings.warn(
                f"partial charges sum to {raw:.4f}, which is not close to a whole "
                f"number; skipping formal-charge assignment for this fragment",
                AmberChargeWarning,
                stacklevel=2,
            )
            continue
        expected_total += net

        if len(frag) == 1:
            # A monatomic fragment is its own counterion: the partial charge on
            # that single atom *is* its formal charge.
            if mol.GetAtomWithIdx(frag[0]).GetFormalCharge() != net:
                _charge_atom(mol.GetAtomWithIdx(frag[0]), net)
            placed_total += net
            continue

        # Charge already on the fragment, so that re-running is a no-op rather
        # than a double assignment.
        existing = sum(mol.GetAtomWithIdx(idx).GetFormalCharge() for idx in frag)
        # Cations first and unconditionally: an over-valent atom is not a valid
        # structure at any net charge.  Only then balance down to `net` with
        # anions -- a zwitterion needs both, so this cannot be an either/or on
        # the sign of `net`.
        positives = _place_positive(mol, frag)
        wanted_negatives = existing + positives - net
        negatives = (
            _place_negative(mol, frag, wanted_negatives) if wanted_negatives > 0 else 0
        )
        placed = existing + positives - negatives

        if placed != net:
            warnings.warn(
                f"partial charges imply a net charge of {net:+d} but {placed:+d} "
                f"was placed: {positives} forced cation site(s) from valence, "
                f"{negatives} of {max(wanted_negatives, 0)} anion site(s) found. "
                f"The bond orders and the partial charges disagree about this "
                f"structure's protonation state",
                AmberChargeWarning,
                stacklevel=2,
            )
        placed_total += placed

    mol.SetIntProp(_NET_CHARGE_PROP, placed_total)
    mol.SetIntProp(_EXPECTED_NET_CHARGE_PROP, expected_total)
    return placed_total


def _build_mol(
    block: _MoleculeBlock,
    sanitize: bool,
    remove_hs: bool,
    strict_types: bool,
    assign_charges: bool = True,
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

    # Before sanitizing: a charged species (ammonium, carboxylate, ...) is
    # indistinguishable from its neutral form in the connection table alone, so
    # recover the formal charges from the partial-charge column first.
    if assign_charges:
        assign_formal_charges_from_partial(mol)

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
