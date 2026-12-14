"""Local dataset and cache locations, independent of the checkout directory."""
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VLA_DATA_ROOT") or Path.cwd()).expanduser().resolve()
PHUMA_ZIP = ROOT / "PHUMA" / "data.zip"
EVERY = ROOT / "humanoid-everyday-partial"
SEED = ROOT / "bones-seed"
HUMANO = Path(os.environ.get("HUMANO_ROOT") or ROOT / "HUMANO").expanduser().resolve()
CACHE = Path(os.environ.get("VLA_CACHE_DIR") or ROOT / "PHUMA" / ".player_cache").expanduser().resolve()


def available_sources():
    return (PHUMA_ZIP.is_file(),
            all((SEED / (name + ".tar.gz")).is_file()
                for name in ("g1", "soma_proportional", "soma_uniform"))
            and any((SEED / "metadata").glob("*v004.parquet")),
            (EVERY / "data").is_dir() or (EVERY / "videos").is_dir())
