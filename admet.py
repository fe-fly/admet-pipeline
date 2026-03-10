#!/usr/bin/env python
"""ADMET prediction pipeline using RDKit descriptors and heuristics."""

import argparse
import csv
import math
import sys
from typing import Dict, List, Optional

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, QED, FilterCatalog, rdMolDescriptors


# ---------------------------------------------------------------------------
# Descriptor functions
# ---------------------------------------------------------------------------

def lipinski_properties(mol) -> Dict:
    """Compute Lipinski Rule-of-Five properties and violation count."""
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    violations = sum([
        mw > 500,
        logp > 5,
        hbd > 5,
        hba > 10,
    ])
    return {
        "MW": round(mw, 2),
        "LogP": round(logp, 2),
        "HBD": hbd,
        "HBA": hba,
        "Lipinski_violations": violations,
    }


def veber_properties(mol) -> Dict:
    """Compute Veber oral-bioavailability descriptors."""
    tpsa = Descriptors.TPSA(mol)
    rot_bonds = Descriptors.NumRotatableBonds(mol)
    return {
        "TPSA": round(tpsa, 2),
        "RotatableBonds": rot_bonds,
    }


def qed_score(mol) -> Dict:
    """Quantitative Estimate of Drug-likeness (Bickerton et al.)."""
    return {"QED": round(QED.qed(mol), 4)}


# ---------------------------------------------------------------------------
# PAINS filter
# ---------------------------------------------------------------------------

_pains_catalog = None


def _get_pains_catalog():
    global _pains_catalog
    if _pains_catalog is None:
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        _pains_catalog = FilterCatalog.FilterCatalog(params)
    return _pains_catalog


def pains_filter(mol) -> Dict:
    """Return True if molecule matches any PAINS alert."""
    catalog = _get_pains_catalog()
    entry = catalog.GetFirstMatch(mol)
    has_pains = entry is not None
    pains_desc = entry.GetDescription() if has_pains else ""
    return {
        "PAINS": has_pains,
        "PAINS_description": pains_desc,
    }


# ---------------------------------------------------------------------------
# Brenk filter (structural alerts)
# ---------------------------------------------------------------------------

# Subset of Brenk unwanted-substructure SMARTS (commonly used alerts).
BRENK_SMARTS = [
    ("[S-]", "thiolate"),
    ("[SX2H0][N]", "SN_bond"),
    ("[#6](=O)[#6](=O)", "1,2-dicarbonyl"),
    ("C(=O)Cl", "acid_halide"),
    ("[N;R0][N;R0]C(=O)", "acyl_hydrazine"),
    ("[C;R0](=O)[O;R0]C(=O)", "acid_anhydride"),
    ("SC#N", "thiocyanate"),
    ("N=NC(=O)", "azo_carbonyl"),
    ("[OH]c1cc([OH])cc([OH])c1", "polyhydroxyphenol"),
    ("[N+](=O)[O-]", "nitro"),
    ("C1(=O)OCC1", "beta_lactone"),
    ("C#C", "alkyne"),
]

_brenk_patterns = None


def _get_brenk_patterns():
    global _brenk_patterns
    if _brenk_patterns is None:
        _brenk_patterns = []
        for sma, name in BRENK_SMARTS:
            pat = Chem.MolFromSmarts(sma)
            if pat is not None:
                _brenk_patterns.append((pat, name))
    return _brenk_patterns


def brenk_filter(mol) -> Dict:
    """Check molecule against Brenk structural-alert SMARTS."""
    alerts = []
    for pat, name in _get_brenk_patterns():
        if mol.HasSubstructMatch(pat):
            alerts.append(name)
    return {
        "Brenk_alerts": len(alerts),
        "Brenk_descriptions": "; ".join(alerts) if alerts else "",
    }


# ---------------------------------------------------------------------------
# ESOL predicted solubility
# ---------------------------------------------------------------------------

def esol_solubility(mol) -> Dict:
    """Predict aqueous solubility using the Delaney ESOL model.

    ESOL equation (Delaney 2004):
        logS = 0.16 - 0.63*cLogP - 0.0062*MW + 0.066*RB - 0.74*AP
    where AP = aromatic proportion = num aromatic atoms / num heavy atoms.
    """
    logp = Descriptors.MolLogP(mol)
    mw = Descriptors.MolWt(mol)
    rb = Descriptors.NumRotatableBonds(mol)
    num_heavy = mol.GetNumHeavyAtoms()
    aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
    ap = aromatic_atoms / num_heavy if num_heavy > 0 else 0.0

    log_s = 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rb - 0.74 * ap
    return {
        "ESOL_logS": round(log_s, 3),
    }


# ---------------------------------------------------------------------------
# BBB permeability heuristic
# ---------------------------------------------------------------------------

def bbb_permeability(mol) -> Dict:
    """Simple BBB permeability prediction based on logP and TPSA.

    Heuristic: a molecule is predicted BBB-permeable if
        logP - 0.01 * TPSA > 0  (roughly: lipophilic & low polar surface)
    and MW < 450.
    """
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    mw = Descriptors.MolWt(mol)
    score = logp - 0.01 * tpsa
    permeable = score > 0 and mw < 450
    return {
        "BBB_score": round(score, 3),
        "BBB_permeable": permeable,
    }


# ---------------------------------------------------------------------------
# Unified pipeline
# ---------------------------------------------------------------------------

PROPERTY_COLUMNS = [
    "name", "smiles",
    "MW", "LogP", "HBD", "HBA", "Lipinski_violations",
    "TPSA", "RotatableBonds",
    "QED",
    "PAINS", "PAINS_description",
    "Brenk_alerts", "Brenk_descriptions",
    "ESOL_logS",
    "BBB_score", "BBB_permeable",
]


def compute_admet(smiles: str, name: str = "") -> Optional[Dict]:
    """Run the full ADMET panel on a single SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    result: Dict = {"name": name, "smiles": smiles}
    result.update(lipinski_properties(mol))
    result.update(veber_properties(mol))
    result.update(qed_score(mol))
    result.update(pains_filter(mol))
    result.update(brenk_filter(mol))
    result.update(esol_solubility(mol))
    result.update(bbb_permeability(mol))
    return result


def print_single(result: Dict) -> None:
    """Pretty-print results for a single compound."""
    print(f"\n{'=' * 50}")
    print(f"  ADMET Report: {result['name'] or result['smiles']}")
    print(f"{'=' * 50}")
    print(f"  SMILES        : {result['smiles']}")
    print()
    print("  --- Lipinski Ro5 ---")
    print(f"  MW            : {result['MW']}")
    print(f"  LogP          : {result['LogP']}")
    print(f"  HBD           : {result['HBD']}")
    print(f"  HBA           : {result['HBA']}")
    print(f"  Violations    : {result['Lipinski_violations']}")
    print()
    print("  --- Veber ---")
    print(f"  TPSA          : {result['TPSA']}")
    print(f"  Rotatable Bds : {result['RotatableBonds']}")
    print()
    print("  --- Drug-likeness ---")
    print(f"  QED           : {result['QED']}")
    print(f"  PAINS         : {result['PAINS']}")
    if result["PAINS_description"]:
        print(f"    alert       : {result['PAINS_description']}")
    print(f"  Brenk alerts  : {result['Brenk_alerts']}")
    if result["Brenk_descriptions"]:
        print(f"    alerts      : {result['Brenk_descriptions']}")
    print()
    print("  --- Predicted Properties ---")
    print(f"  ESOL logS     : {result['ESOL_logS']}")
    print(f"  BBB score     : {result['BBB_score']}")
    print(f"  BBB permeable : {result['BBB_permeable']}")
    print(f"{'=' * 50}\n")


def read_input_csv(path: str) -> List[Dict]:
    """Read a CSV with 'smiles' and 'name' columns."""
    rows = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append({"smiles": row["smiles"].strip(), "name": row.get("name", "").strip()})
    return rows


def write_output_csv(results: List[Dict], path: str) -> None:
    """Write ADMET results to a CSV file."""
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PROPERTY_COLUMNS)
        writer.writeheader()
        for r in results:
            writer.writerow(r)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="ADMET prediction pipeline (RDKit-based)"
    )
    parser.add_argument("--smiles", type=str, help="Single SMILES string to evaluate")
    parser.add_argument("--name", type=str, default="", help="Compound name (single-SMILES mode)")
    parser.add_argument("--input", type=str, help="Input CSV file (columns: smiles, name)")
    parser.add_argument("--output", type=str, help="Output CSV file for batch results")

    args = parser.parse_args()

    if args.smiles:
        result = compute_admet(args.smiles, args.name)
        if result is None:
            print(f"ERROR: could not parse SMILES '{args.smiles}'", file=sys.stderr)
            sys.exit(1)
        print_single(result)

    elif args.input:
        compounds = read_input_csv(args.input)
        results = []
        errors = 0
        for comp in compounds:
            r = compute_admet(comp["smiles"], comp["name"])
            if r is None:
                print(f"WARNING: skipping invalid SMILES '{comp['smiles']}'", file=sys.stderr)
                errors += 1
                continue
            results.append(r)

        out_path = args.output or "admet_report.csv"
        write_output_csv(results, out_path)
        print(f"Processed {len(results)} compounds ({errors} errors) -> {out_path}")

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
