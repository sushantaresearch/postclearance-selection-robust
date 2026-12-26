"""Build the N9 variants of four archived scripts.

N9 repeats the main results at lower post-clearance audit rates. The only thing
that changes is the intercept of the post-clearance audit probability, which
is -1.2 in the archived scripts. This builder copies each archived script and
makes exactly the replacements listed in RULES, each of which must match once.
With the environment variable SEPS_AP unset, a variant computes exactly what
the archived script computes (the intercept defaults to -1.2).

paper1_prop6_verify.py does not use that intercept (it audits the band at a
flat rate b). Its variant lets extra values of b be added to the PART 3 table
through SEPS_P6_EXTRA_B, and it fixes the random seed of the reference model,
which the archived script leaves open (its numbers change from run to run;
see N0/prop6_not_seeded_evidence.txt). So this one variant does not print
what the archived script prints.

Usage:  python make_variants.py <path to the folder revision>
Writes  N9/code_variants/*.py and N9/code_variants/VARIANTS.diff

Made by AI (Claude, model setting Fable 5.2) on 25 Dec 2026.
"""
import difflib
import hashlib
import os
import sys

HEADER = ("# R1 VARIANT of {name} (public repository, commit c7950af). Built by N9/make_variants.py.\n"
          "# The archived file is unchanged in code_archived_c7950af/. All changes are in VARIANTS.diff.\n")

AP_DEF = ('import os; AP=float(os.environ.get("SEPS_AP","-1.2"))   # R1 variant: post-clearance audit intercept (archived value -1.2)\n'
          'print(f"[variant] post-clearance audit intercept AP={AP}")\n')

RULES = {
    "paper1_backbone.py": [
        ("N=60000; SEEDS=12\n",
         "N=60000; SEEDS=12\n" + AP_DEF),
        ("Dp=rng.random(N)<sig(-1.2+0.5*x_val+0.4*x_imp+1.0*cold); Db=rng.random(N)<0.20",
         "Dp=rng.random(N)<sig(AP+0.5*x_val+0.4*x_imp+1.0*cold); Db=rng.random(N)<0.20"),
    ],
    "paper1_policy.py": [
        ("sig = lambda v: 1 / (1 + np.exp(-v))\n",
         "sig = lambda v: 1 / (1 + np.exp(-v))\n" + AP_DEF),
        ("Dp = rng.random(N) < sig(-1.2 + 0.5 * x_val + 0.4 * x_imp + 1.0 * cold)",
         "Dp = rng.random(N) < sig(AP + 0.5 * x_val + 0.4 * x_imp + 1.0 * cold)"),
    ],
    "paper1_coverage.py": [
        ("ALPHA = 0.10  # nominal 90% prediction intervals\n",
         "ALPHA = 0.10  # nominal 90% prediction intervals\n" + AP_DEF),
        ("e_pca = sig(-1.2 + 0.5 * x_val + 0.4 * x_imp + cold_pca * cold)",
         "e_pca = sig(AP + 0.5 * x_val + 0.4 * x_imp + cold_pca * cold)"),
    ],
    "paper1_prop6_verify.py": [
        ("from sklearn.ensemble import HistGradientBoostingRegressor\n",
         "from sklearn.ensemble import HistGradientBoostingRegressor\n"
         'import os; EXTRA_B=[round(float(x),4) for x in os.environ.get("SEPS_P6_EXTRA_B","").split(",") if x.strip()]   # R1 variant: extra band audit rates for PART 3\n'
         'print(f"[variant] extra band audit rates in PART 3: {EXTRA_B}")\n'),
        ("for b in sorted(set([max(0.005,round(0.5*b_star,4)),round(b_star,4),round(1.5*b_star,4),round(2*b_star,4)])):",
         "for b in sorted(set([max(0.005,round(0.5*b_star,4)),round(b_star,4),round(1.5*b_star,4),round(2*b_star,4)]+EXTRA_B)):"),
        # The archived script does not seed its reference model, so its numbers change from run to run
        # (N0/prop6_not_seeded_evidence.txt). The variant fixes the seed so that the N9 table can be reproduced.
        ("                                   min_samples_leaf=80).fit(Xr,Rr)",
         "                                   min_samples_leaf=80,random_state=0).fit(Xr,Rr)   # R1 variant: seed fixed"),
    ],
}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    runs = os.path.abspath(sys.argv[1])
    src_dir = os.path.join(runs, "code_archived_c7950af")
    out_dir = os.path.join(runs, "N9", "code_variants")
    os.makedirs(out_dir, exist_ok=True)
    diff_all = []
    for name, rules in RULES.items():
        with open(os.path.join(src_dir, name), encoding="utf-8", newline="") as f:
            src = f.read()
        new = src
        for old, rep in rules:
            n = new.count(old)
            if n != 1:
                raise SystemExit("%s: pattern found %d times, expected once: %r" % (name, n, old[:60]))
            new = new.replace(old, rep)
        new = HEADER.format(name=name) + new
        with open(os.path.join(out_dir, name), "w", encoding="utf-8", newline="") as f:
            f.write(new)
        d = list(difflib.unified_diff(src.splitlines(keepends=True), new.splitlines(keepends=True),
                                      fromfile="code_archived_c7950af/" + name, tofile="N9/code_variants/" + name, n=1))
        diff_all += d
        added = sum(1 for x in d if x.startswith("+") and not x.startswith("+++"))
        removed = sum(1 for x in d if x.startswith("-") and not x.startswith("---"))
        print("%-26s archived sha256 %s  variant sha256 %s  lines added %d, removed %d"
              % (name, sha(src)[:12], sha(new)[:12], added, removed))
    with open(os.path.join(out_dir, "VARIANTS.diff"), "w", encoding="utf-8", newline="") as f:
        f.writelines(diff_all)
    print("diff written: %d lines" % len(diff_all))


if __name__ == "__main__":
    main()
