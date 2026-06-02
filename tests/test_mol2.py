import os

import pytest
from rdkit import Chem

from rdk_amber import AmberMol2Loader, AmberMol2ParseError, load_amber_mol2

DATA = os.path.join(os.path.dirname(__file__), "data")
METHANOL = os.path.join(DATA, "methanol.mol2")
BENZENE = os.path.join(DATA, "benzene.mol2")


def test_load_methanol_elements():
    mol = load_amber_mol2(METHANOL)
    counts = {}
    for atom in mol.GetAtoms():
        counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
    assert counts == {"C": 1, "O": 1, "H": 4}
    assert mol.GetNumBonds() == 5


def test_methanol_has_conformer_and_props():
    mol = load_amber_mol2(METHANOL)
    assert mol.GetNumConformers() == 1
    conf = mol.GetConformer()
    pos = conf.GetAtomPosition(0)
    assert abs(pos.x - (-0.748)) < 1e-4
    atom = mol.GetAtomWithIdx(0)
    assert atom.GetProp("_AmberAtomType") == "c3"
    assert atom.GetProp("_TriposAtomName") == "C1"
    assert abs(atom.GetDoubleProp("_TriposPartialCharge") - (-0.041)) < 1e-6


def test_methanol_canonical_smiles():
    mol = load_amber_mol2(METHANOL, remove_hs=True)
    assert Chem.MolToSmiles(mol) == "CO"


def test_benzene_aromatic():
    mol = load_amber_mol2(BENZENE, remove_hs=True)
    assert Chem.MolToSmiles(mol) == "c1ccccc1"
    ring_atoms = [a for a in mol.GetAtoms() if a.GetIsAromatic()]
    assert len(ring_atoms) == 6


def test_loader_introspection():
    loader = AmberMol2Loader.from_file(METHANOL)
    assert loader.num_molecules == 1
    assert loader.names == ["methanol"]


def test_from_string_roundtrip():
    with open(METHANOL) as fh:
        text = fh.read()
    mol = AmberMol2Loader.from_string(text).to_rdkit()
    assert mol.GetProp("_Name") == "methanol"


def test_no_molecule_record():
    with pytest.raises(AmberMol2ParseError):
        AmberMol2Loader("nothing here")


def test_unsanitized_build_skips_errors():
    # Even without sanitization the molecule should be constructed.
    mol = load_amber_mol2(BENZENE, sanitize=False)
    assert mol.GetNumAtoms() == 12
