"""The notebook runs end to end on the CPU from a clean interpreter with the smoke configuration, in under ten
minutes, and writes no verdict."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_runs_from_a_clean_interpreter(tmp_path):
    nb = json.loads((ROOT / "notebooks" / "experiment.ipynb").read_text(encoding="utf-8"))
    body = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    script = "def main():\n" + "".join("    " + l + "\n" for l in body.splitlines()) + \
        "\n\nif __name__ == '__main__':\n    main()\n"
    (tmp_path / "nb.py").write_text(script, encoding="utf-8")
    env = dict(os.environ, GAI_CONFIG="config.small.yaml", GAI_OUT=str(tmp_path / "out"))
    t0 = time.perf_counter()
    subprocess.run([sys.executable, str(tmp_path / "nb.py")], cwd=ROOT / "notebooks", env=env, check=True, timeout=600)
    assert time.perf_counter() - t0 < 600
    summary = json.loads((tmp_path / "out" / "smoke_summary.json").read_text(encoding="utf-8"))
    assert summary["verdict"] is None and summary["cells"] == ["A_mixture", "A_moons"]
    assert "GAI-007_fig03_accuracy-surface-heatmap.png" in summary["figures"]
