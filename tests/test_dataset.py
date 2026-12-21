import gzip
import hashlib
import io
import json

import pytest

from prometheus_gap import dataset
from prometheus_gap.cli import main


def test_bad_bytes_fail_before_writing(tmp_path, monkeypatch):
    path = tmp_path / "task.csv"
    monkeypatch.setattr(dataset, "urlopen", lambda *a, **kw: io.BytesIO(b"gap pbe"))
    with pytest.raises(ValueError, match="checksum"):
        dataset.fetch(path, mirror=True)
    assert not path.exists()


def test_preserve_existing_file(tmp_path):
    path = tmp_path / "task.csv"
    path.write_bytes(b"my data")
    with pytest.raises(ValueError, match="checksum"):
        dataset.fetch(path)
    assert path.read_bytes() == b"my data"


def test_archive_conversion_matches_csv(tmp_path, monkeypatch):
    raw = gzip.compress(
        json.dumps(
            {"columns": ["composition", "gap expt"], "data": [["NaCl", 2], ["TiO2", 0.1]]}
        ).encode()
    )
    expected = b"composition,gap expt\nNaCl,2.0\nTiO2,0.1\n"
    monkeypatch.setattr(dataset, "ARCHIVE_SHA", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(dataset, "CSV_SHA", hashlib.sha256(expected).hexdigest())
    monkeypatch.setattr(dataset, "urlopen", lambda *a, **kw: io.BytesIO(raw))
    path = tmp_path / "data" / "task.csv"
    main(["fetch", "--data", str(path)])
    assert path.read_bytes() == expected
    assert dataset.verified_csv(expected.replace(b"\n", b"\r\n")) == expected
    with pytest.raises(ValueError, match="Invalid experimental"):
        dataset.load(path)


def test_corrupted_archive():
    with pytest.raises(ValueError, match="checksum"):
        dataset.convert_archive(b"bad")


@pytest.mark.skipif(not dataset.DEFAULT.exists(), reason="optional local Matbench data")
def test_reference_data():
    from prometheus_gap.chemistry import describe
    from prometheus_gap.experiment import audit

    formulas, y = dataset.load(dataset.DEFAULT)
    stats = audit(list(map(describe, formulas)), y)
    assert stats["zero_gap"] == 2450
    assert stats["unique_compositions"] == 4601
    assert stats["systems"] == 3705
    assert sum(len(set(d["row_folds"])) > 1 for d in stats["repeated_compositions"]) == 2
    assert abs(y - y.mean()).mean() == pytest.approx(1.1432002429044061)
