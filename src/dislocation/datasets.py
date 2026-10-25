from pathlib import Path
import zipfile

from .io import read_dat, file_index

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
EXTRACTED = ROOT / "data" / "extracted"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

DATASETS = {
    "dipoles_fixed": dict(
        archive="Rand_dip_A100_square_edge_b101_g200_L1600.zip",
        label="Dipoles, d = 100 nm",
        seed_offset=1000,
    ),
    "dipoles_gaussian": dict(
        archive="Rand_dip_A100G_square_edge_b101_g200_L1600.zip",
        label="Dipoles, d ~ N(100, 10) nm",
        seed_offset=1000,
    ),
    "dipoles_clustered": dict(
        archive="RDip_Gr_square_L1600_wx_25_wy25_edge_b101_g200.zip",
        label="Clustered dipoles, wx = wy = 25 nm",
        seed_offset=1000,
    ),
    "random_screw_b110": dict(
        archive="Rand_square_screw_b110_g200_R1000.zip",
        label="Random screw, b = [110]",
        seed_offset=2000,
    ),
    "random_screw_b101": dict(
        archive="Rand_square_screw_b101_g200_R1000.zip",
        label="Random screw, b = [101]",
        seed_offset=2000,
    ),
    "random_edge_b101": dict(
        archive="Rand_square_edge_b101_g200_R1000_PBC1.zip",
        label="Random edge, b = [101]",
        seed_offset=2000,
    ),
    "random_edge_b011": dict(
        archive="Rand_square_edge_b011_g200_L1000.zip",
        label="Random edge, b = [011]",
        seed_offset=2000,
    ),
}

DIPOLE_DATASETS = ["dipoles_fixed", "dipoles_gaussian", "dipoles_clustered"]
RANDOM_DATASETS = ["random_screw_b110", "random_screw_b101", "random_edge_b101", "random_edge_b011"]


def dataset_files(key):
    """Paths of the `.dat` files of a dataset, extracting the archive on first use."""
    target = EXTRACTED / key
    if not target.exists() or not any(target.glob("*.dat")):
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(RAW / DATASETS[key]["archive"]) as z:
            for member in z.namelist():
                if member.endswith(".dat"):
                    (target / Path(member).name).write_bytes(z.read(member))
    return sorted(target.glob("*.dat"), key=file_index)


def load_dataset(key, limit=None):
    files = dataset_files(key)
    if limit is not None:
        files = files[:limit]
    return [read_dat(f) for f in files]
