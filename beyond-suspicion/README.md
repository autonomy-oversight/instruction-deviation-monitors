# Beyond Suspicion

Robust audit allocation for AI agents when monitors have complementary blind spots.

Cheap monitors rank agent actions, and scarce trusted audits go to the most suspicious ones. This repository
studies what happens when different monitors miss different kinds of violations and the mix of violation types
at deployment is unknown. It contains the analysis code for the project's first phase, which reuses
2,700 decisions from a delegated hotel-selection environment (two open-weight worker models, three seeds,
three experimental conditions, four violation types) with semantic-entropy and LLM-judge monitor scores.

## What is here

- `scripts/feasibility_check.py` builds the per-decision table from the raw pilot runs and runs the Gate 1 check.
- `scripts/cv_policies_gate2.py` compares audit policies under task-level cross-validation.
- `scripts/robust_allocation_lp.py` solves the robust allocation linear program and runs the Gate 2 test.
- `scripts/exploration_streams.py` simulates deployment streams to study the exploration floor, audit-based
  estimation and anytime-valid detection of monitor degradation.
- `scripts/plot_*.py` draw the figures. `CODE_MAP.md` maps each script to the project plan.
- `envs/` holds the phase II validation environments (A: restaurant booking; B: three-step hotel, restaurant
  and meeting-room errands). They reuse the worker, sampling, semantic-entropy and judge code of the pilot
  repository [`instruction-deviation-monitors`](https://github.com/autonomy-oversight/instruction-deviation-monitors),
  which must be on `PYTHONPATH`. `notebooks/phase2_validation_colab.ipynb` runs them on a Colab T4 GPU.
- `scripts/build_decisions_table.py` turns any set of runs into the table the analysis scripts read.

## Running

```bash
pip install -r requirements.txt
bash run_all.sh path/to/deviation-pilot results
```

The raw `deviation-pilot` runs are not included in this repository. The scripts expect, for each run folder
(`results_main`, `results_seed2`, `results_seed3`, `results_llama_seed42`, `results_llama_seed2`,
`results_llama_seed3`), the files `rows.partial.jsonl` and `judge_scores_stepwise.jsonl`, and for the Qwen runs
`entropy_full.jsonl`.

The full pipeline takes about three minutes on a laptop CPU; no GPU or API access is needed.

To dry-run the new environments without a GPU (numbers meaningless):

```bash
export PYTHONPATH=path/to/instruction-deviation-monitors
python envs/run_env_worker.py --env errands --backend mock --tasks 5 --out /tmp/test
python envs/run_env_judge.py /tmp/test --backend mock
```
