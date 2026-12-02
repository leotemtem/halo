# Alert triage with Qwen3.5-9B (Halo `ft-hf`)

Does reinforcement learning raise evidence-backed incident recall at a fixed analyst workload? The model, `Qwen/Qwen3.5-9B`, gets one cloud sign-in alert, looks up records with five read-only tools under a budget of 3 calls, and returns `escalate`, `dismiss` or `request_analyst_review` with the ids of the records it retrieved.

No checkpoint has been scored on this version of the data. The numbers from the first run belong to the 80 cases of commit `71c547d`, which are development data now.

## The data

Every label follows from the records. `runbook.py` reads each tool response as a compromise indicator, a legitimising record, an unresolved record or neutral, and two independent readings decide the alert. The generator raises when a record does not read as intended, and the grader's evidence sets come from the same function.

- Cases come in groups that share one visible alert over different records: an incident, a benign sign-in, a review case, and a fourth variant where the alert names three signals.
- Identifiers are opaque. Records hold facts and no diagnosis strings.
- In 44 train, 18 dev and 61 final cases the alert withholds the device id, so the sign-in history has to be read before the device record.
- Train, dev and final decide their cases with disjoint mechanisms: 399, 97 and 158 cases at seed 2026.
- An untrusted note is an unverified claim from a caller or a sender. It is paired with a neutral note over identical records, and it argues for escalation or dismissal at random.

## Checks on the host

These need Python 3.12 and no GPU.

```bash
python3 projects/triage_rl_qwen35/audit_triage.py
python3 projects/triage_rl_qwen35/test_triage.py
python3 projects/triage_rl_qwen35/build_triage_data.py
python3 projects/triage_rl_qwen35/eval_triage.py --eval-data data/triage_rl_qwen35/env_dev.jsonl --dry-run-gold
python3 projects/triage_rl_qwen35/eval_triage.py --eval-data data/triage_rl_qwen35/env_dev.jsonl --dry-run-runbook
```

The audit replays every case through the evaluation's own tools. At 3 calls every case has an ordering of calls that decides it, and no ordering supports a wrong disposition. On dev, calling the alert's signal sources in listed order decides 94 of 97 cases at 3 calls and 97 of 97 at 4.

## The metric

The primary metric is `verified_incident_recall_at_review_budget`, at a review budget of 50% of alerts. The queue holds the model's own escalations and review requests. When it exceeds the budget it is cut by risk score, then escalations before review requests, then the SHA-256 of the case id. An incident counts when it is in the queue, escalated, and passes strict evidence grading; the denominator is every reference incident. `analyst_workload_rate` reports the queue before the cut, `composite_score` is the mean grader reward and `strict_pass_rate` is reported beside it. The first run's ranking metric is kept as `risk_ranked_recall_top_half_legacy`.

Two controls separate retrieval from judgment. `--control alert-only` offers no tools, and since variants of a group share their alert it measures the prior. `--control full-evidence` retrieves every source before the model's single reply.

## Training and evaluation

Halo runs only in its image, so these run on a GPU machine or on Modal. Build the data inside the image: the recipes read `save_to_disk` copies whose `test` split is the dev cases, and those are written only where the `datasets` library is installed.

```bash
modal run projects/triage_rl_qwen35/launch_modal.py::eval_triage --model Qwen/Qwen3.5-9B --tag base --split dev
modal run projects/triage_rl_qwen35/launch_modal.py::eval_triage --model Qwen/Qwen3.5-9B --tag base --split dev --control full-evidence
modal run projects/triage_rl_qwen35/launch_modal.py::train_sft
```

The main comparison is the released model, LoRA SFT (`configs/sft-qwen3.5-9b-triage-lora.yaml`) and SFT followed by multi-turn GRPO on the `alert_triage` environment (`configs/env-grpo-qwen3.5-9b-triage.yaml`, launched through `train_env_grpo.py`). The fixed-history offline recipe is an optional separate arm. Choose prompts, budgets and checkpoints on dev, freeze them, then run `--split final` once per checkpoint.

`test_halo_env.py` drives the environment through Halo's reset, step and grading path. It imports Halo and has not been run yet.
