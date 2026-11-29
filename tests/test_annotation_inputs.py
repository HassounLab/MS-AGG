import csv
import json
from reproduction.annotations.flare import prepare, precursor_formula


def test_flare_predicted_formula_does_not_use_reference(tmp_path):
    mgf = tmp_path / "input.mgf"
    mgf.write_text(
        "BEGIN IONS\nNAME=q\nFOLD=test\nFORMULA=C99H99\nPRECURSOR_FORMULA=C99H100\nSMILES=SECRET_GT\nADDUCT=[M+Na]+\nPEPMASS=123.4\n50.1234567 1.0\nEND IONS\n"
    )
    candidates = tmp_path / "pools.jsonl"
    candidates.write_text(
        json.dumps(
            {"query_id": "q", "canons": ["CCO"], "reference_smiles": "SECRET_GT"}
        )
        + "\n"
    )
    formulas = tmp_path / "predicted.tsv"
    formulas.write_text(
        "identifier\tformula\nq\tC2H6O\n"
    )
    work = tmp_path / "flare"
    prepare(mgf, "test", candidates, formulas, work)
    with (work / "flare_test.tsv").open() as stream:
        row = next(csv.DictReader(stream, delimiter="\t"))
    assert row["smiles"] == "q"
    assert row["formula"] == "C2H6O"
    assert row["precursor_formula"] == "C2H6NaO"
    assert all("SECRET_GT" not in p.read_text() for p in work.iterdir())
    assert precursor_formula("C2H6O", "[M+H]+") == "C2H7O"
