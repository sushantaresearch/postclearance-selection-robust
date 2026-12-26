"""N9: the main results at post-clearance audit rates of 5% and 2%.

Runs the N9 variants of three archived scripts (identification ladder, policy
value, conformal coverage) with the post-clearance audit intercept set so that
the population audit rate in the realistic regime is 5% and then 2%. Seeds,
sample sizes and everything else are as archived. The archived rate (about
30%, intercept -1.2) is not re-run here: its results are the N0 logs.
Then runs the variant of the Proposition 6 check once, with the band audit
rates of the three settings added to its PART 3 table and the seed of its
reference model fixed.

Simulation only. No model API is called. API cost: 0.

Usage:  python -u run_n9.py <path to the folder revision>
A finished script is skipped on a re-run (its log holds a return-code line).

Made by AI (Claude, model setting Fable 5.2) on 25 Dec 2026.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import seps_r1_lib as L  # noqa: E402

TARGETS = [("rate05", 0.05), ("rate02", 0.02)]
SCRIPTS = [("paper1_backbone.py", []), ("paper1_policy.py", ["50"]), ("paper1_coverage.py", [])]
TIMEOUT = 4 * 5400


def note(progress, text):
    line = "%s  %s" % (L.stamp(), text)
    print(line, flush=True)
    with open(progress, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_one(script, args, env_extra, cwd, log_path, progress):
    if log_path.exists() and "[return_code:" in log_path.read_text(encoding="utf-8", errors="replace"):
        note(progress, "skip %s (log already complete: %s)" % (script, log_path.parent.name))
        return
    env = os.environ.copy(); env.update(env_extra)
    note(progress, "run  %s %s  %s" % (script, " ".join(args), env_extra))
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-u", script] + args, cwd=str(cwd), capture_output=True,
                           text=True, timeout=TIMEOUT, env=env)
        dt = time.time() - t0
        out = r.stdout
        if r.stderr.strip():
            out += "\n[STDERR]\n" + r.stderr
        out += "\n[wall_time_seconds: %.1f]\n[return_code: %d]\n" % (dt, r.returncode)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        dt = time.time() - t0; out = "[TIMEOUT after %.1fs]\n" % dt; rc = "timeout"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(out, encoding="utf-8")
    note(progress, "done %s  return code %s  wall %.1f s" % (script, rc, dt))


def main():
    runs = Path(sys.argv[1]).resolve()
    out = runs / "N9"
    var_dir = out / "code_variants"
    (out / "logs").mkdir(parents=True, exist_ok=True)
    progress = out / "progress.txt"
    note(progress, "N9 start")

    # settings: intercept rounded to 3 decimals, and the rates that rounded value implies
    settings = {"archived": dict(target=None, a_p=L.AP)}
    for tag, target in TARGETS:
        settings[tag] = dict(target=target, a_p=round(L.solve_ap(target), 3), a_p_unrounded=L.solve_ap(target))
    for tag, s in settings.items():
        r = L.pop_rates(s["a_p"], cold_on=True); r0 = L.pop_rates(s["a_p"], cold_on=False)
        s.update(rate_realistic=r["overall"], rate_band=r["band"], rate_outside_band=r["nonband"],
                 band_share=r["band_share"], rate_no_band_regimes=r0["overall"])
        note(progress, "setting %-9s a_p %+.3f  audit rate (realistic) %.4f  in band %.4f  outside %.4f  regimes without band %.4f"
             % (tag, s["a_p"], r["overall"], r["band"], r["nonband"], r0["overall"]))
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    L.write_environment(str(out), os.path.abspath(__file__), extra=dict(
        variant_sha256={p.name: L.sha256_file(str(p)) for p in sorted(var_dir.glob("*.py"))}))

    scratch = Path(tempfile.mkdtemp(prefix="n9_run_"))
    for f in var_dir.glob("*.py"):
        shutil.copy2(f, scratch / f.name)

    t_all = time.time()
    for tag, _ in TARGETS:
        ap = settings[tag]["a_p"]
        for script, args in SCRIPTS:
            run_one(script, args, {"SEPS_AP": repr(ap)}, scratch, out / "logs" / tag / (script + ".log"), progress)

    extra_b = ",".join("%.4f" % settings[t]["rate_band"] for t in ("rate02", "rate05", "archived"))
    run_one("paper1_prop6_verify.py", [], {"SEPS_P6_EXTRA_B": extra_b}, scratch,
            out / "logs" / "prop6_seeded_with_band_rates" / "paper1_prop6_verify.py.log", progress)

    shutil.rmtree(scratch, ignore_errors=True)
    note(progress, "N9 end. total wall %.0f s" % (time.time() - t_all))


if __name__ == "__main__":
    main()
