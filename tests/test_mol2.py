import os

import pytest
from rdkit import Chem

from rdk_amber import (
    AmberChargeWarning,
    AmberMol2Loader,
    AmberMol2ParseError,
    assign_formal_charges_from_partial,
    load_amber_mol2,
)

DATA = os.path.join(os.path.dirname(__file__), "data")
METHANOL = os.path.join(DATA, "methanol.mol2")
BENZENE = os.path.join(DATA, "benzene.mol2")
METHYLAMMONIUM = os.path.join(DATA, "methylammonium.mol2")
ACETATE = os.path.join(DATA, "acetate.mol2")
SODIUM_ACETATE = os.path.join(DATA, "sodium_acetate.mol2")
GLYCINE = os.path.join(DATA, "glycine_zwitterion.mol2")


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


# -- formal charges ---------------------------------------------------------
def test_cation_sanitizes_and_keeps_charge():
    # Without charge inference this raises: an sp3 N with four bonds is an
    # illegal valence for a neutral nitrogen.
    mol = load_amber_mol2(METHYLAMMONIUM, remove_hs=True)
    assert Chem.MolToSmiles(mol) == "C[NH3+]"
    nitrogen = [a for a in mol.GetAtoms() if a.GetSymbol() == "N"][0]
    assert nitrogen.GetFormalCharge() == 1


def test_cation_without_inference_still_fails():
    with pytest.raises(AmberMol2ParseError):
        load_amber_mol2(METHYLAMMONIUM, assign_charges=False)


def test_anion_is_not_silently_neutralised():
    # This is the quiet failure: a singly-bonded O is a legal neutral hydroxyl,
    # so RDKit adds an implicit H and reads acetate back as acetic acid.
    mol = load_amber_mol2(ACETATE, remove_hs=True)
    assert Chem.MolToSmiles(mol) == "CC(=O)[O-]"
    assert mol.GetIntProp("_AmberNetCharge") == -1


def test_anion_without_inference_is_the_neutral_acid():
    mol = load_amber_mol2(ACETATE, remove_hs=True, assign_charges=False)
    assert Chem.MolToSmiles(mol) == "CC(=O)O"


def test_neutral_molecule_is_untouched():
    mol = load_amber_mol2(METHANOL)
    assert mol.GetIntProp("_AmberNetCharge") == 0
    assert all(a.GetFormalCharge() == 0 for a in mol.GetAtoms())


def test_salt_charges_each_fragment_separately():
    # Net charge over the whole file is zero; summing globally would assign
    # nothing.  Each fragment has to be summed on its own.
    mol = load_amber_mol2(SODIUM_ACETATE, remove_hs=True)
    assert set(Chem.MolToSmiles(mol).split(".")) == {"CC(=O)[O-]", "[Na+]"}
    assert mol.GetIntProp("_AmberNetCharge") == 0


def test_zwitterion_gets_both_signs():
    # Net charge is zero, so a sign-based "is this a cation or an anion?"
    # approach places nothing and the over-valent N still fails to sanitize.
    mol = load_amber_mol2(GLYCINE, remove_hs=True)
    assert Chem.MolToSmiles(mol) == "[NH3+]CC(=O)[O-]"
    assert mol.GetIntProp("_AmberNetCharge") == 0


def test_assignment_is_reported_and_idempotent():
    mol = load_amber_mol2(ACETATE, assign_charges=False)
    assert assign_formal_charges_from_partial(mol) == -1
    # Re-running finds the site already charged and does not double up.
    assert assign_formal_charges_from_partial(mol) == -1


def test_inconsistent_file_records_both_charges():
    # Bond orders say the amidine N must be +1; partial charges say the molecule
    # is -1.  The structure is still built, but the disagreement is recorded so
    # a caller can reject it without having to catch the warning.
    with open(ACETATE) as fh:
        # Same acetate, but with the methyl carbon given a fourth heavy-atom
        # bond it cannot have -- an unplaceable valence error.
        text = fh.read().replace(
            "      2 C2          1.5000    0.0000    0.0000 c         1 MOL       0.8010",
            "      2 N2          1.5000    0.0000    0.0000 n         1 MOL       0.8010",
        )
    with pytest.warns(AmberChargeWarning, match="disagree about this structure"):
        mol = AmberMol2Loader.from_string(text).to_rdkit(sanitize=False)
    assert mol.GetIntProp("_AmberNetChargeFromPartial") == -1
    assert mol.GetIntProp("_AmberNetCharge") != -1


def test_consistent_file_agrees_on_both_charges():
    mol = load_amber_mol2(ACETATE)
    assert mol.GetIntProp("_AmberNetCharge") == -1
    assert mol.GetIntProp("_AmberNetChargeFromPartial") == -1


def test_non_integer_charge_sum_warns_and_skips():
    with open(ACETATE) as fh:
        text = fh.read()
    # Perturb one partial charge well past the tolerance.
    text = text.replace("-0.8000", "-0.3000", 1)
    with pytest.warns(AmberChargeWarning, match="not close to a whole number"):
        mol = AmberMol2Loader.from_string(text).to_rdkit(sanitize=False)
    assert all(a.GetFormalCharge() == 0 for a in mol.GetAtoms())


def test_missing_charge_column_is_left_alone():
    text = "\n".join(
        [
            "@<TRIPOS>MOLECULE",
            "nocharge",
            "    2     1     1     0     0",
            "SMALL",
            "No Charge or Current Charge",
            "@<TRIPOS>ATOM",
            "      1 C1     0.000  0.000  0.000 c3   1 MOL",
            "      2 O1     1.430  0.000  0.000 oh   1 MOL",
            "@<TRIPOS>BOND",
            "     1    1    2 1",
        ]
    )
    mol = AmberMol2Loader.from_string(text).to_rdkit()
    assert mol.GetIntProp("_AmberNetCharge") == 0
    assert all(a.GetFormalCharge() == 0 for a in mol.GetAtoms())
