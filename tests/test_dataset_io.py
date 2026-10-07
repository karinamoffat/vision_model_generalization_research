"""Unit tests for split-archive extraction and header-only label checks, on synthetic data."""

import hashlib
import io
import shutil
import tarfile
import zipfile

import numpy as np
import pytest

from src.dataset_io import (
    digest_files,
    extract_split_tar,
    npy_shape,
    split_part_names,
    frame_file,
    train_video_file,
)

pytestmark = pytest.mark.skipif(shutil.which("tar") is None, reason="needs a tar binary")


def _make_split_zip(tmp_path, files: dict[str, bytes], part_size: int = 700):
    """Build zip{ readme.txt, ds.tar.gz.aa, .ab, ... } mimicking the ShanghaiTech release."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    blob = buf.getvalue()
    parts = [blob[i : i + part_size] for i in range(0, len(blob), part_size)]
    assert len(parts) >= 3, "test needs several parts to exercise concatenation"
    zp = tmp_path / "splits.zip"
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("splits/readme.txt", "cat ds.tar.gz.* > ds.tar.gz")
        # written out of order on purpose: extraction must sort
        for i in reversed(range(len(parts))):
            z.writestr(f"splits/ds.tar.gz.a{chr(ord('a') + i)}", parts[i])
    return zp, parts


def _files():
    rng = np.random.default_rng(0)
    return {
        "ds/keep/a.bin": rng.bytes(1500),
        "ds/keep/sub/b.bin": rng.bytes(900),
        "ds/skip/big.bin": bytes(5000),
        "ds/also/c.bin": b"c" * 10,
    }


def test_part_names_sorted_and_exclude_readme(tmp_path):
    zp, parts = _make_split_zip(tmp_path, _files())
    names = split_part_names(zp, "ds.tar.gz")
    assert names == sorted(names) and len(names) == len(parts)
    assert all("readme" not in n for n in names)


def test_missing_stem_raises(tmp_path):
    zp, _ = _make_split_zip(tmp_path, _files())
    with pytest.raises(FileNotFoundError):
        split_part_names(zp, "nope.tar.gz")


def test_selective_extraction_is_byte_identical_and_skips_rest(tmp_path):
    files = _files()
    zp, parts = _make_split_zip(tmp_path, files)
    dest = tmp_path / "out"
    digests = extract_split_tar(
        zp, split_part_names(zp, "ds.tar.gz"), dest, ["ds/keep", "ds/also"]
    )
    for name in ["ds/keep/a.bin", "ds/keep/sub/b.bin", "ds/also/c.bin"]:
        assert (dest / name).read_bytes() == files[name]
    assert not (dest / "ds/skip").exists()
    # part digests describe the parts exactly, in concatenation order
    assert [d.sha256 for d in digests] == [hashlib.sha256(p).hexdigest() for p in parts]
    assert sum(d.n_bytes for d in digests) == sum(len(p) for p in parts)


def test_absent_member_raises(tmp_path):
    zp, _ = _make_split_zip(tmp_path, _files())
    with pytest.raises(RuntimeError):
        extract_split_tar(zp, split_part_names(zp, "ds.tar.gz"), tmp_path / "o", ["ds/none"])


def test_empty_member_list_refused(tmp_path):
    zp, _ = _make_split_zip(tmp_path, _files())
    with pytest.raises(ValueError):
        extract_split_tar(zp, split_part_names(zp, "ds.tar.gz"), tmp_path / "o", [])


@pytest.mark.parametrize("version", [(1, 0), (2, 0)])
def test_npy_shape_reads_header_only(tmp_path, version):
    p = tmp_path / "m.npy"
    arr = np.zeros(265, dtype=np.int64)
    with p.open("wb") as fh:
        np.lib.format.write_array(fh, arr, version=version)
    assert npy_shape(p) == (265,)
    # header-only: truncating the data section must not matter
    data_start = p.stat().st_size - arr.nbytes
    with p.open("r+b") as fh:
        fh.truncate(data_start)
    assert npy_shape(p) == (265,)


def test_digest_files_order_independent_and_content_sensitive(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"1")
    b.write_bytes(b"2")
    d1 = digest_files([a, b])
    assert d1 == digest_files([b, a])
    b.write_bytes(b"3")
    assert digest_files([a, b]) != d1


def test_frame_and_video_paths(tmp_path):
    assert frame_file(tmp_path, "01_0014", 0) == tmp_path / "testing/frames/01_0014/000.jpg"
    assert frame_file(tmp_path, "01_0014", 264).name == "264.jpg"
    assert train_video_file(tmp_path, "01_001") == tmp_path / "training/videos/01_001.avi"
    with pytest.raises(ValueError):
        frame_file(tmp_path, "01_0014", 1000)
    with pytest.raises(ValueError):
        frame_file(tmp_path, "01_0014", -1)


def test_paths_resolve_on_the_real_dataset_if_present():
    """Every test frame listed in the manifest maps to a file that exists."""
    import pandas as pd
    from src.config import REPO_ROOT

    manifest = REPO_ROOT / "results" / "data_manifest_shanghaitech.csv"
    root = REPO_ROOT / "data" / "shanghaitech"
    if not (manifest.is_file() and root.is_dir()):
        pytest.skip("dataset or manifest not present")
    df = pd.read_csv(manifest, dtype={"video_id": str})
    for r in df[df.split == "test"].itertuples():
        assert frame_file(root, r.video_id, 0).is_file()
        assert frame_file(root, r.video_id, r.n_frames - 1).is_file()
    for r in df[df.split == "train"].itertuples():
        assert train_video_file(root, r.video_id).is_file()
