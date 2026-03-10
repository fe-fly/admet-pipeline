"""Tests for the ADMET prediction pipeline."""

import csv
import os
import tempfile

import pytest
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from admet import compute_admet, read_input_csv, write_output_csv, PROPERTY_COLUMNS


# Known drug SMILES
DRUGS = {
    "aspirin":   "CC(=O)Oc1ccccc1C(=O)O",
    "caffeine":  "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "metformin": "CN(C)C(=N)NC(=N)N",
}


# ---- basic computation tests ----

@pytest.mark.parametrize("name,smi", list(DRUGS.items()))
def test_compute_without_errors(name, smi):
    """All known drugs should compute without returning None."""
    result = compute_admet(smi, name)
    assert result is not None
    # Every expected column should be present
    for col in PROPERTY_COLUMNS:
        assert col in result, f"Missing column {col} for {name}"


def test_invalid_smiles():
    """Invalid SMILES should return None."""
    assert compute_admet("NOT_A_SMILES") is None


# ---- Lipinski tests ----

def test_aspirin_lipinski_zero_violations():
    r = compute_admet(DRUGS["aspirin"], "aspirin")
    assert r["Lipinski_violations"] == 0


@pytest.mark.parametrize("name,smi", list(DRUGS.items()))
def test_lipinski_ranges(name, smi):
    r = compute_admet(smi, name)
    assert 50 < r["MW"] < 1000
    assert -5 < r["LogP"] < 10
    assert r["Lipinski_violations"] >= 0


# ---- QED tests ----

@pytest.mark.parametrize("name,smi", list(DRUGS.items()))
def test_qed_in_range(name, smi):
    r = compute_admet(smi, name)
    assert 0.0 <= r["QED"] <= 1.0, f"QED out of range for {name}"


def test_qed_aspirin_reasonable():
    """Aspirin is a well-known drug; QED should be moderate-to-high."""
    r = compute_admet(DRUGS["aspirin"], "aspirin")
    assert r["QED"] > 0.3


# ---- PAINS tests ----

@pytest.mark.parametrize("name,smi", list(DRUGS.items()))
def test_pains_false_for_known_drugs(name, smi):
    r = compute_admet(smi, name)
    assert r["PAINS"] is False, f"{name} should not be PAINS-flagged"


# ---- Veber tests ----

@pytest.mark.parametrize("name,smi", list(DRUGS.items()))
def test_veber_properties(name, smi):
    r = compute_admet(smi, name)
    assert r["TPSA"] >= 0
    assert r["RotatableBonds"] >= 0


# ---- ESOL tests ----

@pytest.mark.parametrize("name,smi", list(DRUGS.items()))
def test_esol_computed(name, smi):
    r = compute_admet(smi, name)
    assert isinstance(r["ESOL_logS"], float)


# ---- BBB tests ----

@pytest.mark.parametrize("name,smi", list(DRUGS.items()))
def test_bbb_computed(name, smi):
    r = compute_admet(smi, name)
    assert isinstance(r["BBB_score"], float)
    assert isinstance(r["BBB_permeable"], bool)


# ---- CSV round-trip test ----

def test_csv_output_roundtrip():
    """Write results to CSV, read back, verify contents."""
    results = []
    for name, smi in DRUGS.items():
        r = compute_admet(smi, name)
        results.append(r)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        write_output_csv(results, tmp_path)

        # Read back and verify
        with open(tmp_path, newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)

        assert len(rows) == len(DRUGS)
        # Check header columns
        assert set(PROPERTY_COLUMNS).issubset(set(reader.fieldnames))
        # Verify one known value
        aspirin_row = [r for r in rows if r["name"] == "aspirin"][0]
        assert aspirin_row["Lipinski_violations"] == "0"
    finally:
        os.unlink(tmp_path)


def test_csv_input_roundtrip():
    """Create an input CSV, read it, compute ADMET, write output."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as tmp:
        writer = csv.DictWriter(tmp, fieldnames=["smiles", "name"])
        writer.writeheader()
        for name, smi in DRUGS.items():
            writer.writerow({"smiles": smi, "name": name})
        in_path = tmp.name

    out_path = in_path + "_out.csv"

    try:
        compounds = read_input_csv(in_path)
        assert len(compounds) == len(DRUGS)

        results = [compute_admet(c["smiles"], c["name"]) for c in compounds]
        assert all(r is not None for r in results)

        write_output_csv(results, out_path)
        assert os.path.exists(out_path)

        with open(out_path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == len(DRUGS)
    finally:
        os.unlink(in_path)
        if os.path.exists(out_path):
            os.unlink(out_path)
