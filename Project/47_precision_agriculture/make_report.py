"""Runs the project scripts and saves their terminal output as a clean web page
(outputs/results.html), so you can show it in a browser instead of a terminal.
Run:  python make_report.py"""
import base64
import html
import re
import subprocess
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

STEPS = [
    ("Part A + B (Units I, II): classes, pandas, Patsy, statsmodels, scikit-learn", "farm_model.py"),
    ("Part C (Unit III): NumPy broadcasting, ufuncs, strides, Numba", "part_c_numpy.py"),
    ("Part D (Unit IV): structured arrays, memmap, HDF5, njit, plots", "part_d_storage.py"),
    ("Part E (Unit V): PySpark, packaged module, neural network", "part_e_spark_dl.py"),
]

# Lines containing any of these are hidden from the report (harmless noise only).
NOISE = ("Picked up JAVA_TOOL_OPTIONS", "log4j", "setLogLevel", "WARN", "[Stage",
         "SUCCESS: The process", "ERROR Executor", "ERROR TaskSetManager",
         # added: harmless Spark / Windows messages
         "Missing Python executable", "shuffle.py", "psutil", "support with spilling",
         "is not recognized as an internal", "operable program or batch file")
JUNK = re.compile(r"^\s+at \S+|^\s*Caused by:|^\s*\.\.\. \d+ (more|common)")


def clean(text):
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)          # remove colour codes
    text = text.replace("\r", "\n")                      # Spark progress bars
    lines = [l for l in text.split("\n")
             if not any(n in l for n in NOISE) and not JUNK.match(l)]
    return "\n".join(l.rstrip() for l in lines).strip()


def run(script):
    start = time.time()
    p = subprocess.run([sys.executable, "-W", "ignore", script], cwd=BASE,
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=900)
    return p.returncode, clean(p.stdout + "\n" + p.stderr), round(time.time() - start, 1)


def image_tag(path):
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img alt="Part D report" src="data:image/png;base64,{data}">'


def main():
    cards = []
    for title, script in STEPS:
        print("Running", script, "...")
        code, output, secs = run(script)
        badge = ('<span class="ok">Success</span>' if code == 0
                 else f'<span class="bad">Error (code {code})</span>')
        extra = image_tag(OUT / "part_d_report.png") if script == "part_d_storage.py" else ""
        cards.append(f"""
<section>
  <h2>{html.escape(title)}</h2>
  <p class="cmd">$ python {script} &nbsp; {badge} &nbsp; <span class="t">{secs}s</span></p>
  <pre>{html.escape(output)}</pre>{extra}
</section>""")

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Assignment 47: Results</title>
<style>
body{{font-family:Georgia,serif;background:#f6f8f7;color:#1d2b28;margin:0}}
main{{max-width:900px;margin:0 auto;padding:24px 16px 48px}}
h1{{margin:0 0 4px}} .sub{{color:#5d6f6a;font-family:system-ui,sans-serif;margin:0 0 24px}}
section{{background:#fff;border:1px solid #d9e2df;border-radius:10px;padding:16px;margin-bottom:20px}}
h2{{font-size:18px;margin:0 0 8px}}
.cmd{{font-family:Consolas,monospace;font-size:14px;margin:0 0 8px}}
pre{{background:#eef3f1;border-radius:8px;padding:12px;white-space:pre-wrap;word-break:break-word;font:13px/1.5 Consolas,monospace;margin:0}}
img{{max-width:100%;margin-top:12px;border:1px solid #d9e2df;border-radius:8px}}
.ok{{background:#dff3ec;color:#14624f;padding:2px 8px;border-radius:10px;font:600 12px system-ui}}
.bad{{background:#fbe4e0;color:#9b2c1d;padding:2px 8px;border-radius:10px;font:600 12px system-ui}}
.t{{color:#5d6f6a}}
</style></head><body><main>
<h1>Precision Agriculture: Crop Yield &amp; Irrigation Optimizer</h1>
<p class="sub">Assignment 47 | Advanced Python for ML | Trisha Anil Thepale | generated {datetime.now():%d %b %Y, %H:%M}</p>
{''.join(cards)}
</main></body></html>"""

    target = OUT / "results.html"
    target.write_text(page, encoding="utf-8")
    print("Saved:", target)
    webbrowser.open(target.as_uri())


if __name__ == "__main__":
    main()