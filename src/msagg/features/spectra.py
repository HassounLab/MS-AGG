"""Read spectra without using reference structures as inference inputs."""

import re
import numpy as np

ELEMENTS = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si"]


def read_mgf(path, fold=None):
    metadata, peaks = None, []
    with open(path) as stream:
        for raw in stream:
            line = raw.strip()
            if line == "BEGIN IONS":
                if metadata is not None:
                    raise ValueError("Nested MGF record")
                metadata, peaks = {}, []
            elif line == "END IONS":
                if metadata is None:
                    raise ValueError("Unmatched MGF record end")
                if fold is None or metadata.get("fold", "").lower() == fold:
                    identity = (
                        metadata.get("identifier")
                        or metadata.get("name")
                        or metadata.get("title")
                    )
                    if not identity or not peaks:
                        raise ValueError("MGF records require an identifier and peaks")
                    a = np.asarray(peaks, dtype=np.float64)
                    if not np.isfinite(a).all() or (a < 0).any():
                        raise ValueError("Invalid spectral peaks")
                    pmz = metadata.get("precursor_mz", metadata.get("pepmass", ""))
                    if not pmz:
                        raise ValueError(f"Missing precursor m/z: {identity}")
                    yield dict(
                        query_id=identity,
                        mz=a[:, 0],
                        intensity=a[:, 1],
                        precursor_mz=float(pmz.split()[0]),
                        formula=metadata.get("formula", ""),
                        precursor_formula=metadata.get("precursor_formula", ""),
                        adduct=metadata.get("adduct", metadata.get("ionization", "")),
                        collision_energy=metadata.get("collision_energy", ""),
                        instrument=metadata.get("instrument_type", ""),
                    )
                metadata = None
            elif metadata is not None:
                if "=" in line:
                    key, value = line.split("=", 1)
                    metadata[key.lower()] = value
                elif line and not line.startswith("#"):
                    fields = line.split()
                    peaks.append((float(fields[0]), float(fields[1])))
    if metadata is not None:
        raise ValueError("Unterminated MGF record")


def prepare_peaks(spectrum, count=60):
    mz, intensity = spectrum["mz"], spectrum["intensity"]
    if len(mz) > count:
        top = np.argsort(intensity)[-count:]
        mz, intensity = mz[top], intensity[top]
    order = np.argsort(mz)
    values = np.zeros((count, 2), dtype=np.float32)
    values[: len(mz), 0] = mz[order]
    values[: len(mz), 1] = intensity[order]
    return values, (values[:, 0] > 1e-9).astype(np.uint8)


def metadata_vector(spectrum, mask, benchmark, formula):
    counts = np.zeros(len(ELEMENTS), dtype=np.float32)
    for element, value in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if element in ELEMENTS:
            counts[ELEMENTS.index(element)] += float(value or 1)
    if benchmark == "massspecgym":
        counts /= 50.0
        count = len(spectrum["mz"])
    elif benchmark == "spectraverse":
        count = int(mask.sum())
    else:
        raise ValueError(benchmark)
    mz = np.asarray(
        spectrum["mz"], dtype=np.float32 if benchmark == "spectraverse" else np.float64
    )
    span = float(np.max(mz) - np.min(mz))
    return np.r_[
        np.log1p(spectrum["precursor_mz"]) / 7, count / 60, span / 1000, counts
    ].astype(np.float32)
