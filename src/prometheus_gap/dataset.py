"""Load only the fingerprinted experimental task. No implicit network access."""

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

DEFAULT = Path("data/matbench_expt_gap.csv")
ARCHIVE = "https://ml.materialsproject.org/projects/matbench_expt_gap.json.gz"
ARCHIVE_SHA = "783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2"
MIRROR = (
    "https://raw.githubusercontent.com/Akshitpal95/ModelLab-AI-Experimentation-Platform/"
    "bdce2dc927aea6a76129cdb9d145dcbcee4e6104/Back-end/matbench_expt_gap.csv"
)
CSV_SHA = "db705b656ae2cae36d7e9145d73c1f447ea8818c8a8719994004e0d842fbe5f0"
COLUMNS = ["composition", "gap expt"]
# The Materials Project archive answers HTTP 403 to urllib's default
# "Python-urllib" agent; identifying the client explicitly is enough.
USER_AGENT = "prometheus-gap/0.1"


def verified_csv(raw: bytes) -> bytes:
    raw = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != CSV_SHA:
        raise ValueError("CSV checksum mismatch. Check source, ordering and target.")
    return raw


def convert_archive(raw: bytes) -> bytes:
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected Matminer archive checksum.")
    table = json.loads(gzip.decompress(raw))
    if table["columns"] != COLUMNS:
        raise ValueError("Expected composition and gap expt columns.")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows((formula, float(gap)) for formula, gap in table["data"])
    return verified_csv(buf.getvalue().encode())


def fetch(path: Path, mirror: bool = False) -> None:
    if path.exists():
        verified_csv(path.read_bytes())
        return
    request = Request(MIRROR if mirror else ARCHIVE, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=45) as response:
        raw = response.read(2_000_000)
    clean = verified_csv(raw) if mirror else convert_archive(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(clean)


def load(path: Path) -> tuple[list[str], np.ndarray]:
    raw = verified_csv(path.read_bytes())
    reader = csv.DictReader(io.StringIO(raw.decode()))
    if reader.fieldnames != COLUMNS:
        raise ValueError("Unexpected dataset schema.")
    rows = list(reader)
    gaps = np.array([float(row["gap expt"]) for row in rows])
    if len(rows) != 4604 or not np.isfinite(gaps).all() or (gaps < 0).any():
        raise ValueError("Invalid experimental band gaps.")
    return [row["composition"] for row in rows], gaps
