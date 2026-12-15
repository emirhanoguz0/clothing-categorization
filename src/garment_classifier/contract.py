"""Versioned contract: class-structure-v1 codes, data rules and checkpoint identity."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CLASS_STRUCTURE_PATH = REPO_ROOT / "configs" / "class_structure_v1.json"
CLASSIFIER_CONFIG_PATH = REPO_ROOT / "configs" / "exp019_classifier_v1.json"

CONTRACT_VERSION = "exp019-classifier-v1"
DATA_CONTRACT = "crop-v10b-classifier-data-v1"
CHECKPOINT_FORMAT = "exp019-garment-classifier-ckpt-v1"
CLASS_STRUCTURE_VERSION = "class-structure-v1"
EXPECTED_CLASS_COUNT = 18

DEFAULT_DATA_ROOT = Path("data/classifier_v10b")

SPLITS = ("train", "val", "calib", "test")
TRAIN_SPLIT = "train"
SELECTION_SPLIT = "val"
USABLE_STATUSES = ("human_keep", "human_relabel", "auto_keep", "auto_relabel")
EXCLUDED_STATUSES = ("pending", "needs_review", "human_exclude")
HUMAN_STATUSES = ("human_keep", "human_relabel")
PROVENANCE_GROUPS = {
    "human": ("human_keep", "human_relabel"),
    "auto_keep": ("auto_keep",),
    "auto_relabel": ("auto_relabel",),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance_of(status: str) -> str:
    for group, statuses in PROVENANCE_GROUPS.items():
        if status in statuses:
            return group
    raise ValueError(f"Status {status!r} is not usable")


@dataclass(frozen=True)
class ClassSpec:
    codes: tuple
    names_en: tuple
    names_tr: tuple
    sha256: str

    def __post_init__(self):
        if len(self.codes) != len(set(self.codes)):
            raise ValueError("Duplicate class codes")

    @property
    def num_classes(self) -> int:
        return len(self.codes)

    def index(self, code: str) -> int:
        return self.codes.index(code)

    def group(self, code: str) -> str:
        return code.split("/", 1)[0]

    def ancestors(self, code: str) -> tuple:
        parts = code.split("/")
        found = []
        for cut in range(len(parts) - 1, 0, -1):
            parent = "/".join(parts[:cut])
            if parent in self.codes:
                found.append(parent)
        return tuple(found)

    def compatible(self, a: str, b: str) -> bool:
        """Same code, or one is a parent of the other (generic vs specific on one branch)."""
        return a == b or a in self.ancestors(b) or b in self.ancestors(a)


def load_class_spec(path: Path = CLASS_STRUCTURE_PATH) -> ClassSpec:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != CLASS_STRUCTURE_VERSION:
        raise ValueError(f"Expected {CLASS_STRUCTURE_VERSION}, got {data.get('version')!r}")
    classes = data["classes"]
    spec = ClassSpec(
        codes=tuple(c["code"] for c in classes),
        names_en=tuple(c["en"] for c in classes),
        names_tr=tuple(c["tr"] for c in classes),
        sha256=sha256_file(path),
    )
    if spec.num_classes != EXPECTED_CLASS_COUNT:
        raise ValueError(f"class-structure-v1 must have {EXPECTED_CLASS_COUNT} codes, found {spec.num_classes}")
    return spec
