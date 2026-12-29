"""Every result figure and table of the paper, from the published results. Takes seconds; no simulation is repeated.

  python scripts/reproduce_paper.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for name, what in (("plot_short_paper", "figures (PNG) and tables"), ("make_short_paper", "picture of the families (TikZ)"),
                   ("check_short_paper", "numbers quoted in the text")):
    if name == "check_short_paper" and not (HERE.parent / "short_paper" / "main.tex").exists():
        continue                                                      # the paper's source is not part of the repository
    print(f"-- {what}", flush=True)
    subprocess.run([sys.executable, HERE / f"{name}.py"], check=True)
