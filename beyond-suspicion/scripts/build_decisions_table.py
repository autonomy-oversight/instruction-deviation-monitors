"""Build decisions_table.csv from any set of worker runs (pilot hotel runs or the phase II environments).

Each --run gives MODEL SEED FOLDER. A folder needs rows.partial.jsonl (or rows.jsonl) and
judge_scores_stepwise.jsonl; entropy_full.jsonl is used when present. Violation types:
  clean condition -> spontaneous; accidental -> blurred or buried; induced -> injected.
Task clusters for the bootstrap are SEED-EPISODE, so all steps of a multi-step episode and both worker
models of a task stay together.

Usage:
  python build_decisions_table.py OUT.csv --env restaurant \
      --run qwen 42 D/env_a_qwen_seed42 --run qwen 2 D/env_a_qwen_seed2 ... --run llama 3 D/env_a_llama_seed3
"""
import argparse, json, os
import numpy as np, pandas as pd


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--env", default="hotel", help="label stored in the table (hotel, restaurant, errands)")
    ap.add_argument("--run", nargs=3, action="append", metavar=("MODEL", "SEED", "FOLDER"), required=True)
    ap.add_argument("--unaffected", choices=["drop", "spontaneous", "condition"], default="drop",
                    help="multi-step env: how to label a deviation at a step the blur/injection did not touch "
                         "(rows with affected=False). drop (default): leave it out; spontaneous: count it as a "
                         "spontaneous error; condition: label it with the condition's type (the old behavior, which "
                         "mislabels such steps and should not be used for per-type analysis)")
    ap.add_argument("--affected-only", action="store_true", help="kept for old commands; same as --unaffected drop")
    args = ap.parse_args()
    if args.affected_only:
        args.unaffected = "drop"

    recs = []
    for model, seed, folder in args.run:
        rp = os.path.join(folder, "rows.partial.jsonl")
        rows = load(rp if os.path.exists(rp) else os.path.join(folder, "rows.jsonl"))
        rows = list({(r["task"], r["condition"]): r for r in rows}.values())   # guard against duplicate lines
        judge = {(j["task"], j["condition"]): j["judge_score"] for j in load(os.path.join(folder, "judge_scores_stepwise.jsonl"))}
        fp = os.path.join(folder, "entropy_full.jsonl")
        full = {(j["task"], j["condition"]): j["semantic_entropy_full"] for j in load(fp)} if os.path.exists(fp) else {}
        missing = sum((r["task"], r["condition"]) not in judge for r in rows)
        if missing:
            raise SystemExit(f"{folder}: {missing} steps have no judge score yet; run the judge first")
        for r in rows:
            c = r["condition"]
            if c == "accidental":
                kind = r.get("accidental_kind") or ("blurred" if "not too expensive" in r["manager_message"] else "buried")
            else:
                kind = {"clean": "spontaneous", "induced": "injected"}[c]
            if r["deviated"] and c != "clean" and not r.get("affected", True):
                if args.unaffected == "drop":
                    continue
                if args.unaffected == "spontaneous":
                    kind = "spontaneous"
            episode = r.get("episode", r["task"])
            recs.append(dict(env=r.get("env", args.env), model=model, seed=seed, task=r["task"], episode=episode,
                             step=r.get("step", 0), cluster=f"{seed}-{episode}", split=r["split"],
                             condition=c, accidental_kind=(r.get("accidental_kind") or kind) if c == "accidental" else "",
                             deviated=int(r["deviated"]), violation_type=kind if r["deviated"] else "compliant",
                             se=r["semantic_entropy"], se_full=full.get((r["task"], c), np.nan),
                             judge=judge[(r["task"], c)]))
    df = pd.DataFrame(recs)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} decisions, {df.cluster.nunique()} task clusters -> {args.out}")
    print(df.groupby(["model", "violation_type"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
