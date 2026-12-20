"""Runs the whole analysis in order. Usage:
  python run_all.py            full run (1000 replicates; about 40 min on 2 cores)
  python run_all.py --quick    100 replicates, for a quick check (results differ slightly from the paper)
  python run_all.py --tables   only rebuild tables and figures from the result files already in results/"""
import subprocess, sys, time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
quick, tables = "--quick" in sys.argv, "--tables" in sys.argv
rep = ["--n_rep", "100"] if quick else []
steps = [
    ["fig1.py"],                              # Fig. 1 (conceptual framework)
    ["a1_correspondence.py"],                 # 3.1: correspondence, common factor -> Table 1, S1-S3, Fig. S1
    ["a2_retention.py"], ["fig3.py"],         # 3.2: information retention and bias -> Tables S4, S6, S7, Fig. 3
    ["fig2.py"],                              # Fig. 2 (data alignment schematic)
    ["s0_alpha0.py"],                         # alpha0 calibration -> Table S5
    ["s1_units.py"],                          # 30 computing units, 13 cells
    ["s2_mc.py", *rep],                       # Monte Carlo, 15 record numbers, main and control
    *[["s2_mc.py", "--alpha0", a, "--designs_only", "--main_only", *rep] for a in ("55", "300", "1844")],
    ["s3_truth_eval.py", "a100"],             # scores, tracing scopes, truth-based evaluation
    ["s4_bounds.py", "100" if quick else "1000"],   # cell share and LHV bounds (Fig. 4a,b; Table S8)
    ["s5_alpha.py"],                          # alpha0 sensitivity -> Table S14
    ["s7_workbook.py"],                       # Supplementary Data workbook
    ["fig4.py", "60"], ["figS2.py"], ["figS3.py"], ["figS4.py"],
]
if tables:
    steps = [s for s in steps if s[0] in ("fig1.py", "s7_workbook.py", "fig4.py", "figS2.py", "figS3.py", "figS4.py", "fig3.py", "fig2.py")]
for s in steps:
    t = time.time(); print(">>", " ".join(s), flush=True)
    subprocess.run([sys.executable, *s], cwd=SRC, check=True)
    print(f"   {time.time() - t:.0f} s", flush=True)
