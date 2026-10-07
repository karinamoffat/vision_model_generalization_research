"""Raw dataset handling: selective extraction from split archives, and integrity checks.

ShanghaiTech ships as `shanghaitech.tar.gz` split into parts (`.aa`, `.ab`, ...),
which the release readme says to `cat` together and extract. Here the parts are
streamed in order straight from the download zip into an external `tar`, so the
merged archive is never written to disk and only the members we need are extracted.
The bytes extracted are identical to the readme's route; `sha256` of every part is
recorded so the input can be checked against any other copy of the release.

Label files are never loaded here. `npy_shape` reads only the `.npy` header, so a
label file's length can be checked without reading its values (instructions.md:
test labels are read only inside `src/metrics.py`).
"""

from __future__ import annotations

import hashlib
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHUNK = 4 << 20


@dataclass(frozen=True)
class PartDigest:
    """One split-archive part as streamed: its name inside the zip, size, and hash."""

    name: str
    n_bytes: int
    sha256: str


def split_part_names(zip_path: Path, stem: str) -> list[str]:
    """Names of `<stem>.aa`, `<stem>.ab`, ... inside `zip_path`, in concatenation order."""
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(
            n for n in z.namelist() if Path(n).name.startswith(stem + ".")
        )
    if not names:
        raise FileNotFoundError(f"no parts named {stem}.* in {zip_path}")
    return names


def extract_split_tar(
    zip_path: Path,
    part_names: list[str],
    dest: Path,
    members: list[str],
    tar_exe: str = "tar",
) -> list[PartDigest]:
    """Stream concatenated `part_names` from `zip_path` into `tar -xz`, extracting `members`.

    `members` are archive paths (directories extract recursively). Anything not
    listed is decompressed in passing but never written. Returns a digest per part.
    Raises if `tar` exits non-zero, e.g. because a listed member is absent.
    """
    if not members:
        raise ValueError("refusing to extract with an empty member list")
    dest.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [tar_exe, "-xzf", "-", "-C", str(dest), *members],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    digests: list[PartDigest] = []
    try:
        with zipfile.ZipFile(zip_path) as z:
            for name in part_names:
                h = hashlib.sha256()
                n = 0
                with z.open(name) as fh:
                    while chunk := fh.read(CHUNK):
                        h.update(chunk)
                        n += len(chunk)
                        proc.stdin.write(chunk)
                digests.append(PartDigest(name, n, h.hexdigest()))
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{tar_exe} exited {rc}: {err.strip()}")
    return digests


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def digest_files(paths: list[Path]) -> str:
    """One hash over a sorted set of files: sha256 of '<name> <sha256>' lines."""
    lines = "".join(f"{p.name} {sha256_file(p)}\n" for p in sorted(paths))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def npy_shape(path: Path) -> tuple[int, ...]:
    """Shape of a `.npy` array from its header only; the array data is never read."""
    with path.open("rb") as fh:
        version = np.lib.format.read_magic(fh)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(fh)
        elif version == (2, 0):
            shape, _, _ = np.lib.format.read_array_header_2_0(fh)
        else:
            raise ValueError(f"unsupported .npy version {version}: {path}")
    return tuple(shape)


@dataclass(frozen=True)
class VideoInfo:
    n_frames: int
    fps: float
    width: int
    height: int


def video_info(path: Path) -> VideoInfo:
    """Container metadata plus a decoded frame count (container counts can be wrong)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return VideoInfo(n_frames=n, fps=fps, width=w, height=h)


def image_size(path: Path) -> tuple[int, int]:
    """(width, height) of a decoded image; raises if it does not decode."""
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"cannot decode image: {path}")
    return int(img.shape[1]), int(img.shape[0])


def frame_file(root: Path, video_id: str, frame_index: int) -> Path:
    """File holding frame `frame_index` (original numbering, from 0) of a test video.

    `root` is the dataset root (e.g. data/shanghaitech). Test videos are folders of
    zero-padded 3-digit JPGs, e.g. testing/frames/01_0014/000.jpg.
    """
    if not 0 <= frame_index <= 999:
        raise ValueError(f"frame_index out of range for 3-digit names: {frame_index}")
    return root / "testing" / "frames" / video_id / f"{frame_index:03d}.jpg"


def train_video_file(root: Path, video_id: str) -> Path:
    """File for a training video, e.g. training/videos/01_001.avi."""
    return root / "training" / "videos" / f"{video_id}.avi"
