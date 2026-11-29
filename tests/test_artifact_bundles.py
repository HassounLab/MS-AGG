import json
import os
import subprocess
import sys
import pytest
from reproduction.artifacts.install_bundle import install_group


@pytest.mark.parametrize(("archive_name", "installed_name"), [
    ("models/weights.bin", "models/weights.bin"),
    ("msagg_mistcf_mass_20261006/mistcf_test.tsv", "formulas/massspecgym/test.tsv"),
])
def test_multipart_roundtrip_and_existing_file_protection(tmp_path, archive_name, installed_name):
    source = tmp_path / "source"
    source.mkdir()
    data = os.urandom(2**21)
    (source / "weights.bin").write_bytes(data)
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            dict(
                version="test",
                files=[
                    dict(
                        group="models",
                        source="weights.bin",
                        path=archive_name,
                        bytes=len(data),
                    )
                ],
            )
        )
    )
    bundle = tmp_path / "bundle"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "reproduction.artifacts.build_bundle",
            "--root",
            str(source),
            "--plan",
            str(plan),
            "--output",
            str(bundle),
            "--part-mib",
            "1",
        ],
        check=True,
        capture_output=True,
    )
    manifest = json.loads((bundle / "artifacts.json").read_text())["groups"]["models"]
    assert len(manifest["parts"]) > 1
    cache = tmp_path / "cache"
    cache.mkdir()
    output = tmp_path / "installed"
    output.mkdir()
    install_group(manifest, str(bundle), cache, output)
    assert (output / installed_name).read_bytes() == data
    install_group(manifest, str(bundle), cache, output)
    (output / installed_name).write_bytes(b"changed by user")
    with pytest.raises(ValueError, match="replace existing"):
        install_group(manifest, str(bundle), cache, output)


def test_artifact_rejects_escape_before_download(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    record = dict(parts=[], files=[dict(path="../outside", bytes=1, sha256="")])
    with pytest.raises(ValueError):
        install_group(record, str(tmp_path), tmp_path, output)
