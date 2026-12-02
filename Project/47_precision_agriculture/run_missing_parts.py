"""Runs the requirement-gap scripts in order. Each one prints what it skipped if a
library is missing."""
import subprocess, sys

for script in ["part_c_idw_et.py", "part_a_fieldzone.py", "part_b_patsy.py",
               "part_d_rasters.py", "part_e_parquet_fastai.py"]:
    print(f"\n=== {script} ===")
    subprocess.run([sys.executable, script], check=False)
