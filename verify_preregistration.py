"""Recompute the preregistration hash: SHA-256 of the frozen block of the preregistration, a separator, and
the configuration it was frozen with (line endings normalised to LF). It must equal the value in metadata.yaml.

    python verify_preregistration.py
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAIRS = [
    ("PREREGISTRATION.md", "config.yaml", "60753fd34a9aa73c7c094affa2c191b10692077fb3365e0ad7035300e3f10e17"),
]


def lf(path):
    return (ROOT / path).read_text(encoding="utf-8").replace("\r\n", "\n")


def digest(prereg, config):
    block = lf(prereg).split("<!-- FROZEN:BEGIN -->")[1].split("<!-- FROZEN:END -->")[0]
    return hashlib.sha256((block + "\n---\n" + lf(config)).encode("utf-8")).hexdigest()


ok = True
for prereg, config, recorded in PAIRS:
    h = digest(prereg, config)
    print(f"{prereg} + {config}: {h} {'matches' if h == recorded else 'DOES NOT MATCH'}")
    ok = ok and h == recorded
sys.exit(0 if ok else 1)
