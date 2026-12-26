"""N9 summary: the main results at three post-clearance audit rates, side by side.

Reads the logs written by the archived scripts (N0, the archived rate) and by
their N9 variants (5% and 2%), takes the main numbers out of the printed lines
and writes them to N9_summary.csv and N9_SUMMARY.md. Every number is copied
from a log line by pattern; a pattern that does not match stops the script.

Usage:  python summarize_n9.py <path to the folder revision>

Made by AI (Claude, model setting Fable 5.2) on 25 Dec 2026.
"""
import csv
import json
import os
import re
import sys

NUM = r"([+-]?\d+(?:\.\d+)?)"


def must(pattern, text, what):
    m = re.search(pattern, text)
    if not m:
        raise SystemExit("pattern not found (%s): %s" % (what, pattern))
    return m


def block_after(lines, anchor, tag, n):
    """The n lines starting at the first line that contains tag, after the line that contains anchor."""
    a = next(i for i, l in enumerate(lines) if anchor in l)
    b = next(i for i in range(a, len(lines)) if tag in lines[i])
    return lines[b:b + n]


def parse_backbone(text):
    lines = text.splitlines()
    out = {}
    for tag, key in (("[BENIGN", "benign"), ("[CONFOUND-ONLY", "confound"), ("[REALISTIC", "realistic")):
        blk = "\n".join(block_after(lines, "B. ESTIMATION", tag, 4))
        m = must(r"naive\s+%s\+/-%s\s+IPW_clr\s+%s\+/-%s\s+AIPW_clr\s+%s\+/-%s" % ((NUM,) * 6), blk, key + " line 1")
        out[key + "_naive"], out[key + "_ipw_clr"], out[key + "_aipw_clr"] = float(m.group(1)), float(m.group(3)), float(m.group(5))
        m = must(r"delayed-plugin\s+%s\+/-%s\s+PCA-AIPW\(design\)\s+%s\+/-%s\s+blind-anchor\s+%s\+/-%s" % ((NUM,) * 6), blk, key + " line 2")
        out[key + "_design"], out[key + "_design_hw"] = float(m.group(3)), float(m.group(4))
        m = must(r"Gamma\*_oracle (\S+)\s+covers truth @G=2\.0 (\d+)/(\d+)", blk, key + " line 3")
        out[key + "_gamma_star"] = m.group(1)
        m = must(r"Manski floor %s%% ceiling %s%%" % (NUM, NUM), blk, key + " line 4")
        out[key + "_manski_floor"], out[key + "_manski_ceiling"] = float(m.group(1)), float(m.group(2))
    for tag, key in (("[BENIGN", "benign"), ("[REALISTIC", "realistic")):
        blk = block_after(lines, "C. HELD-OUT", tag, 1)[0]
        m = must(r"clearance cap@5%% %s%%\s+PCA-design cap %s%%\s+uplift\s+%s\+/-%s" % ((NUM,) * 4), blk, key + " block C")
        out[key + "_cap_clr_12"], out[key + "_cap_design_12"], out[key + "_uplift_12"], out[key + "_uplift_12_hw"] = [float(m.group(j)) for j in (1, 2, 3, 4)]
    m = must(r"D\. INSPECTED-ONLY.*naive %s\+/-%s pts\s+robust %s\+/-%s pts" % ((NUM,) * 4), text, "block D")
    out["evalbias_naive_12"], out["evalbias_robust_12"], out["evalbias_robust_12_hw"] = float(m.group(1)), float(m.group(3)), float(m.group(4))
    return out


def parse_policy(text):
    out = {}
    for tag, key in (("REALISTIC", "realistic"), ("BENIGN", "benign")):
        m = must(r"\[%s\s*\] clearance cap\s+%s%%\s+design cap\s+%s%%\s+uplift\(MoR\)\s+%s\+/-%s\s+uplift\(RoM\)\s+%s" % ((tag,) + (NUM,) * 5), text, "policy " + key)
        out[key + "_cap_clr_50"], out[key + "_cap_design_50"], out[key + "_uplift_mor_50"], out[key + "_uplift_mor_50_hw"], out[key + "_uplift_rom_50"] = [float(m.group(j)) for j in range(1, 6)]
    for k in (1, 2, 5, 10, 20):
        m = must(r"top-\s*%d%%\s+uplift\s+%s\+/-%s" % (k, NUM, NUM), text, "budget sweep %d" % k)
        out["uplift_top%02d_50" % k], out["uplift_top%02d_50_hw" % k] = float(m.group(1)), float(m.group(2))
    m = must(r"D\. INSPECTED-ONLY.*naive %s\+/-%s pts\s+selection-robust %s\+/-%s pts" % ((NUM,) * 4), text, "policy D")
    out["evalbias_naive_50"], out["evalbias_robust_50"], out["evalbias_robust_50_hw"] = float(m.group(1)), float(m.group(3)), float(m.group(4))
    return out


def parse_coverage(text):
    out = {}
    num_or_nan = r"([+-]?\d+(?:\.\d+)?|nan)"
    for name, key in (("marginal, clearance arm", "marg_clr"), ("marginal, post-clearance arm (wtd 1/e_pca)", "marg_pca_w"),
                      ("Mondrian, post-clearance arm", "mond_pca"), ("Mondrian, clearance arm", "mond_clr")):
        m = re.search(r"(?m)^\s+%s\s+%s\s+%s\s+%s\s+(\S+)\s*$" % (re.escape(name), num_or_nan, num_or_nan, num_or_nan), text)
        if not m:
            raise SystemExit("pattern not found (part A %s)" % key)
        out[key + "_all"], out[key + "_band"], out[key + "_out"], out[key + "_ncal"] = m.group(1), m.group(2), m.group(3), m.group(4)
    m = must(r"coverage\|cold %s%%\s+coverage\|noncold %s%%\s+marginal %s%%\s+median width %s" % ((NUM,) * 4), text, "part B line")
    out["cqr_band"], out["cqr_out"], out["cqr_all"], out["cqr_median_width"] = [float(m.group(j)) for j in (1, 2, 3, 4)]
    for lv in (100, 90, 80, 70, 60, 50):
        m = re.search(r"(?m)^\s+%d%%\s+%s\s+%s%%\s*$" % (lv, NUM, NUM), text)
        if not m:
            raise SystemExit("pattern not found (part B level %d)" % lv)
        out["mae_auto_%03d" % lv], out["defer_duty_%03d" % lv] = float(m.group(1)), float(m.group(2))
    # part C, first row (cold_pca = 1.0): design AIPW bias and band coverage at N=20000
    m = re.search(r"(?m)^\s+1\.0\s+%s\s+%s\s+%s\s+%s\s+%s\s*$" % ((NUM,) * 5), text)
    if not m:
        raise SystemExit("pattern not found (part C row 1.0)")
    out["partC_p5_e_band"], out["partC_bias"], out["partC_sd"], out["partC_band_cover"], out["partC_ncal"] = [float(m.group(j)) for j in range(1, 6)]
    return out


def parse_prop6(text):
    out = {}
    m = must(r"pi_B=%s\s+n_B=(\d+)\s+tau2=%s\s+omega2=%s" % (NUM, NUM, NUM), text, "prop6 header")
    out["pi_B"], out["n_B"], out["tau2"], out["omega2"] = float(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))
    m = must(r"precision floor sqrt\(tau2/n_B\)=%s\s+b_prec=%s\s+b_conf=%s\s+b\*=%s\s+pi_B\*b\*=%s" % ((NUM,) * 5), text, "prop6 part 3")
    out["s_floor"], out["b_prec"], out["b_conf"], out["b_star"], out["piB_bstar"] = [float(m.group(j)) for j in range(1, 6)]
    out["part3"] = [dict(b=float(a), se=float(b), se_ok=c, overcov=float(d), overcov_ok=e, both=f)
                    for a, b, c, d, e, f in re.findall(r"b=%s: SE=%s \((OK|FAIL)\)\s+overcov=%s \((OK|FAIL)\)\s+both=(True|False)" % (NUM, NUM, NUM), text)]
    if not out["part3"]:
        raise SystemExit("pattern not found (prop6 part 3 rows)")
    return out


def main():
    runs = os.path.abspath(sys.argv[1])
    n9 = os.path.join(runs, "N9")
    settings = json.load(open(os.path.join(n9, "settings.json"), encoding="utf-8"))
    src = {"archived": os.path.join(runs, "N0", "logs"), "rate05": os.path.join(n9, "logs", "rate05"), "rate02": os.path.join(n9, "logs", "rate02")}
    res = {}
    for tag, d in src.items():
        rd = lambda name: open(os.path.join(d, name + ".log"), encoding="utf-8").read()
        for name in ("paper1_backbone.py", "paper1_policy.py", "paper1_coverage.py"):
            if "[return_code: 0]" not in rd(name):
                raise SystemExit("%s: %s did not end with return code 0" % (tag, name))
        r = {}
        r.update(parse_backbone(rd("paper1_backbone.py"))); r.update(parse_policy(rd("paper1_policy.py"))); r.update(parse_coverage(rd("paper1_coverage.py")))
        res[tag] = r
    p6 = parse_prop6(open(os.path.join(n9, "logs", "prop6_seeded_with_band_rates", "paper1_prop6_verify.py.log"), encoding="utf-8").read())

    order = ["archived", "rate05", "rate02"]
    keys = list(res["archived"].keys())
    with open(os.path.join(n9, "N9_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["quantity"] + ["%s (a_p %+.3f, audit rate %.2f%%)" % (t, settings[t]["a_p"], 100 * settings[t]["rate_realistic"]) for t in order])
        for k in keys:
            w.writerow([k] + [res[t][k] for t in order])
    json.dump(dict(settings=settings, results=res, prop6=p6), open(os.path.join(n9, "N9_summary.json"), "w", encoding="utf-8"), indent=1)

    def row(label, key, fmt="%+.1f", hw=None):
        cells = []
        for t in order:
            v = res[t][key]
            c = (fmt % v) if isinstance(v, float) else str(v)
            if hw:
                c += " (+/- %.1f)" % res[t][hw]
            cells.append(c)
        return "| %s | %s |" % (label, " | ".join(cells))

    L = []
    L.append("# N9: main results at three post-clearance audit rates")
    L.append("")
    L.append("Simulated data only. Made by `summarize_n9.py` from the run logs; every number below is copied from a log line.")
    L.append("Seeds, sample sizes and code are those of the archived scripts. Only the intercept of the post-clearance audit probability changes.")
    L.append("")
    L.append("## Settings")
    L.append("")
    L.append("| | Archived | 5% | 2% |")
    L.append("|---|---|---|---|")
    L.append("| Intercept of the audit probability | %+.3f | %+.3f | %+.3f |" % tuple(settings[t]["a_p"] for t in order))
    L.append("| Audit rate, all declarations (realistic regime) | %.2f%% | %.2f%% | %.2f%% |" % tuple(100 * settings[t]["rate_realistic"] for t in order))
    L.append("| Audit rate inside the blind band | %.2f%% | %.2f%% | %.2f%% |" % tuple(100 * settings[t]["rate_band"] for t in order))
    L.append("| Audit rate outside the band | %.2f%% | %.2f%% | %.2f%% |" % tuple(100 * settings[t]["rate_outside_band"] for t in order))
    L.append("| Audit rate in the two regimes without a band | %.2f%% | %.2f%% | %.2f%% |" % tuple(100 * settings[t]["rate_no_band_regimes"] for t in order))
    L.append("")
    L.append("Rates are population values from numerical integration of the audit probability.")
    L.append("")
    L.append("## Identification ladder (Table 2 of the manuscript): percent bias against the realised mean, N = 60,000, 12 seeds")
    L.append("")
    L.append("| | Archived | 5% | 2% |")
    L.append("|---|---|---|---|")
    for reg, name in (("benign", "Benign"), ("confound", "Confounded"), ("realistic", "Realistic")):
        L.append(row("%s: design estimator (+/- 1.96 SD/sqrt(12))" % name, reg + "_design", hw=reg + "_design_hw"))
    for reg, name in (("benign", "Benign"), ("confound", "Confounded"), ("realistic", "Realistic")):
        L.append(row("%s: clearance IPW" % name, reg + "_ipw_clr"))
        L.append(row("%s: clearance AIPW" % name, reg + "_aipw_clr"))
    L.append(row("Realistic: breakdown value on the clearance arm, median [min-max]", "realistic_gamma_star"))
    L.append(row("Realistic: assumption-free lower bound", "realistic_manski_floor", fmt="%+.0f%%"))
    L.append("")
    L.append("The clearance-arm columns do not depend on the post-clearance audit rate (same seeds, same clearance draws), so they are the same in all three columns.")
    L.append("")
    L.append("## Targeting: share of recoverable duty captured at an audit capacity of 5% of declarations")
    L.append("")
    L.append("| | Archived | 5% | 2% |")
    L.append("|---|---|---|---|")
    L.append(row("Clearance-trained score, 50 seeds", "realistic_cap_clr_50", fmt="%.1f%%"))
    L.append(row("Post-clearance-trained score, 50 seeds", "realistic_cap_design_50", fmt="%.1f%%"))
    L.append(row("Uplift, mean of ratios (+/- 1.96 SD/sqrt(50))", "realistic_uplift_mor_50", hw="realistic_uplift_mor_50_hw"))
    L.append(row("Uplift, ratio of means", "realistic_uplift_rom_50"))
    L.append(row("Benign regime (control): uplift, mean of ratios", "benign_uplift_mor_50", hw="benign_uplift_mor_50_hw"))
    for k in (1, 2, 5, 10, 20):
        L.append(row("Uplift at capacity %d%%" % k, "uplift_top%02d_50" % k, hw="uplift_top%02d_50_hw" % k))
    L.append(row("Evaluation on inspected declarations only, selection-robust policy: field minus oracle, points", "evalbias_robust_50", hw="evalbias_robust_50_hw"))
    L.append("")
    L.append("## Conformal coverage by stratum (nominal 90%), N = 40,000, 40/30/30 split, 8 seeds")
    L.append("")
    L.append("| | Archived | 5% | 2% |")
    L.append("|---|---|---|---|")
    L.append(row("Marginal interval, clearance arm: all declarations", "marg_clr_all", fmt="%s"))
    L.append(row("Marginal interval, clearance arm: blind band", "marg_clr_band", fmt="%s"))
    L.append(row("Weighted marginal interval, post-clearance arm: blind band", "marg_pca_w_band", fmt="%s"))
    L.append(row("Calibration within strata, post-clearance arm: blind band", "mond_pca_band", fmt="%s"))
    L.append(row("Calibration within strata, post-clearance arm: outside the band", "mond_pca_out", fmt="%s"))
    L.append(row("Band calibration points, post-clearance arm (mean)", "mond_pca_ncal", fmt="%s"))
    L.append(row("Band calibration points, clearance arm (mean)", "mond_clr_ncal", fmt="%s"))
    L.append(row("Adaptive intervals (6 seeds): blind band", "cqr_band", fmt="%.1f%%"))
    L.append(row("Adaptive intervals (6 seeds): outside the band", "cqr_out", fmt="%.1f%%"))
    L.append(row("Share of duty in the deferred set when the widest 10% are deferred", "defer_duty_090", fmt="%.1f%%"))
    L.append(row("Share of duty in the deferred set when the widest 30% are deferred", "defer_duty_070", fmt="%.1f%%"))
    L.append("")
    L.append("## Allocation check (Proposition 6)")
    L.append("")
    L.append("From the variant of `paper1_prop6_verify.py`, which audits the band at one flat rate b. Targets as archived: standard error of the band mean at most 0.15, over-coverage at most 0.05, nominal 90%. The variant fixes the seed of the reference model; the archived script does not, and its numbers change a little from run to run (`N0/prop6_not_seeded_evidence.txt`). The standard errors are Monte Carlo estimates from 200 replicates (about 5% relative error each).")
    L.append("")
    L.append("- Band share %.3f; band size %d of 60,000; minimum rate for precision b_prec = %.4f; for conformal informativeness b_conf = %.4f; minimum band audit rate b* = %.4f (%.2f%% of all declarations)."
             % (p6["pi_B"], p6["n_B"], p6["b_prec"], p6["b_conf"], p6["b_star"], 100 * p6["piB_bstar"]))
    L.append("")
    L.append("| Band audit rate b | Where it comes from | Standard error of the band mean | Target 0.15 met | Over-coverage | Target 0.05 met | Both |")
    L.append("|---|---|---|---|---|---|---|")
    band = {round(settings[t]["rate_band"], 4): t for t in order}
    for r in p6["part3"]:
        src_ = {"archived": "band rate at the archived setting", "rate05": "band rate at the 5% setting", "rate02": "band rate at the 2% setting"}.get(band.get(round(r["b"], 4)), "multiple of b* (archived table)")
        L.append("| %.4f | %s | %.4f | %s | %+.3f | %s | %s |" % (r["b"], src_, r["se"], r["se_ok"], r["overcov"], r["overcov_ok"], r["both"]))
    L.append("")
    with open(os.path.join(n9, "N9_SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
