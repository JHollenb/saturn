from pathlib import Path

import pytest

from mdb_lanes.assay_custody import remove_source_store


def test_source_deletion_refuses_non_assay_root(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "selected.json").write_text("{}")
    with pytest.raises(ValueError, match="canonical assay"):
        remove_source_store(source, tmp_path)
    assert source.exists()


@pytest.mark.parametrize("source", [Path("/data/a/mdb/qualification/job-012345abcdef"),
                                    Path("/data/a/saturn-open-bench-families/old")])
def test_source_deletion_refuses_root_and_other_store(source):
    with pytest.raises(ValueError, match="outside"):
        remove_source_store(source, Path("/data/a/mdb/qualification/job-012345abcdef"))


@pytest.mark.parametrize("base", ["/data/a/mdb/qualification", "/data/b/mdb/qualification"])
def test_canonical_volume_keeps_path_boundary(base):
    root = Path(base) / "job-012345abcdef"
    with pytest.raises(ValueError, match="outside"):
        remove_source_store(root / ".." / "other-job" / "source", root)


def test_ext4_volume_rejects_non_job_identity():
    with pytest.raises(ValueError, match="canonical assay"):
        remove_source_store("/data/b/mdb/qualification/old/session",
                            "/data/b/mdb/qualification/old")
