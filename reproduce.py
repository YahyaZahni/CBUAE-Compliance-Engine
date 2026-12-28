"""Rebuild every output from the sources, then run all checks. One command, any OS:

    python reproduce.py             # the built-in synthetic sample, Steps 1 to 8
    python reproduce.py --public    # the same, then the institution composed from public datasets (two manual downloads, see README)
    python reproduce.py --until 3   # stop after Step 3; PyTorch and XGBoost are needed from Step 4 on

No LLM is called. If data/llm_runs/ holds the logged answers of an earlier run, the LLM results are recomputed from them; without
them only the keyword baseline and the template summaries are reported (README, Step 3, says how to run an LLM). What people
entered is kept: rule approvals in data/step3/ and the workbooks in data/step8/validation/.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from cbuae_conformity.config import opa_path  # noqa: E402

LOG = ROOT / "data" / "llm_runs"
KEEP = {"approved", "review_log.jsonl", "validation"}          # human work inside the generated folders
GENERATED = {"sample": ["outputs/step1", "outputs/step8", "data/raw_sample", "data/processed", *(f"data/step{n}" for n in range(3, 9))],
             "public": ["data/public"]}                        # data/raw is rewritten by prepare_public


def module(name, *args):
    return [sys.executable, "-W", "ignore", "-m", name if name == "pytest" else f"cbuae_conformity.{name}", *args]


def logged_model():
    """The model whose answers the log holds (LLM_MODEL if set, else the most frequent one)."""
    if os.environ.get("LLM_MODEL"):
        return os.environ["LLM_MODEL"]
    n = Counter(json.loads(p.read_text(encoding="utf-8"))["model"] for p in LOG.glob("*.json"))
    return n.most_common(1)[0][0] if n else None


def stages(data, model):
    """(step, [(name, commands run one after the other), ...]): the entries of one stage do not depend on each other."""
    d, llm, sample = ["--data", data], model is not None, data == "sample"
    evaluate = module("step3", "evaluate", *d)
    return [
        (1, [("Step 1, catalogue, OSCAL, sample policy", [[sys.executable, "-W", "ignore", "catalogue/build_catalogue.py"]])] if sample else []),
        (2, [("Step 2, evidence base and answer key", ([] if sample else [module("prepare_public")]) + [module("pipeline", "sample" if sample else "run", *d)])]),
        (3, [("Step 3, rule inputs and reference rules", [module("step3", "inputs", *d)])]),
        (3, ([("Step 3, coverage check", [module("step3", "coverage", *([] if llm else ["--no-llm"]))])] if sample else [])
            + ([("Step 3, generated rules", ([module("step3", "translate")] if sample else []) + [evaluate])] if llm else [])),
        # these three train many models at once: one after the other, or a laptop runs out of memory
        (4, [("Step 4, access graph, GNN and baselines", [module("step4", *d)])]),
        (4, [] if sample else [("Step 4, real access decisions (Amazon)", [module("amazon_eval")])]),
        (5, [("Step 5, traffic classifier", [module("step5", *d)])]),
        (6, [("Step 6, determinations and evidence gaps", [module("step6", *d)])]),
        (7, [("Step 7, comparison with rules only and with audits", [module("step7", *d)]),
             ("Step 8, findings, explanations, governance", [module("step8", *d, *(["--llm"] if llm and sample else []))])]),
    ]


def run(entries, env):
    """Run the entries at the same time and print each one's output when it is done."""
    def one(entry):
        name, commands = entry
        t0, text = time.time(), ""
        for c in commands:
            r = subprocess.run(c, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            shown = " ".join(["python", *c[3:]] if c[0] == sys.executable else ["opa", *c[1:]])
            text += f"$ {shown}\n{r.stdout.decode('utf-8', errors='replace').rstrip()}\n"
            if r.returncode:
                return name, text, time.time() - t0, False
        return name, text, time.time() - t0, True
    ok = True
    with ThreadPoolExecutor(max(1, min(len(entries), (os.cpu_count() or 4) // 2))) as ex:
        for name, text, seconds, good in ex.map(one, entries):
            print(f"\n=== {name}\n{text}--- {'done' if good else 'FAILED'} in {seconds:.0f}s", flush=True)
            ok &= good
    if not ok:
        sys.exit("\nStopped: a stage failed.")


def clean(folder):
    if not folder.exists():
        return
    for p in folder.iterdir():
        if p.name not in KEEP:
            shutil.rmtree(p) if p.is_dir() else p.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--public", action="store_true", help="also build and assess the institution composed from public datasets")
    ap.add_argument("--until", type=int, default=8, metavar="STEP", help="last step to run")
    a = ap.parse_args()
    model, t0 = logged_model(), time.time()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONUTF8": "1", "LLM_PROVIDER": "replay", "LLM_MODEL": model or ""}
    print(f"LLM answers: {f'replayed from the log ({model})' if model else 'none logged, LLM parts are left out'}")
    for data in ["sample", *(["public"] if a.public else [])]:
        for folder in GENERATED[data]:
            clean(ROOT / folder)
        for step, entries in stages(data, model):
            if step <= a.until and entries:
                run([(f"{n} ({data})", c) for n, c in entries], env)
    if a.until >= 8:
        run([("Figures", [module("figures")])], env)
    run([("Checks, seeded Rego tests", [[opa_path(), "test", "--v1-compatible", "rules/cbuae", "rules/tests"]])]
        + [(f"Checks, {p.name}", [module("pytest", "-q", f"tests/{p.name}")]) for p in sorted((ROOT / "tests").glob("test_*.py"))], env)
    print(f"\nAll stages completed in {(time.time() - t0) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
