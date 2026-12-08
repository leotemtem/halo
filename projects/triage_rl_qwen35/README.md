# Alert triage with Qwen3.5-9B (Halo `ft-hf`)

Does reinforcement learning raise evidence-backed incident recall at a fixed analyst workload? The model, `Qwen/Qwen3.5-9B`, gets one cloud sign-in alert, looks up records with five read-only tools under a budget of 3 calls, and returns `escalate`, `dismiss` or `request_analyst_review` with the ids of the records it retrieved.

The first run used the 80 cases from commit `71c547d`. Compare checkpoints on the current dev split with the same decoding settings and tool budget.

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

New held-out cases, drawn at any seed other than 2026 with the mechanisms of the final split, come from the same generator. It writes one file and leaves the frozen splits alone. A group that repeats a frozen case would be left out.

```bash
python3 projects/triage_rl_qwen35/build_triage_data.py --fresh-eval-seed 2027 --fresh-eval-out /tmp/triage_fresh.jsonl
python3 projects/triage_rl_qwen35/eval_triage.py --model <model> --eval-data /tmp/triage_fresh.jsonl --chat-template jinja-templates/qwen3/qwen3.5-native.jinja --seeds 42 --batch-size 16 --max-new-tokens 1536
```

The audit replays every case through the evaluation's own tools. At 3 calls every case has an ordering of calls that decides it, and no ordering supports a wrong disposition. On dev, calling the alert's signal sources in listed order decides 94 of 97 cases at 3 calls and 97 of 97 at 4.

## The metric

The primary metric is `verified_incident_recall_at_review_budget`, at a review budget of 50% of alerts. The queue holds the model's own escalations and review requests. When it exceeds the budget it is cut by risk score, then escalations before review requests, then the SHA-256 of the case id. An incident counts when it is in the queue, escalated, and passes strict evidence grading; the denominator is every reference incident. `analyst_workload_rate` reports the queue before the cut, `composite_score` is the mean grader reward and `strict_pass_rate` is reported beside it. The first run's ranking metric is kept as `risk_ranked_recall_top_half_legacy`.

`--control alert-only` tests decisions from the alert. `--control full-evidence` supplies all five sources before a single reply. `--control gold-replay` uses the same prompt and tool transcript as SFT and scores one final reply after the two or three reference calls. It tests the decision and citations with a sufficient set of records already available.

## Training and evaluation

Halo runs only in its image, so these run on a GPU machine or on Modal. Build the data inside the image: the recipes read `save_to_disk` copies whose `test` split is the dev cases, and those are written only where the `datasets` library is installed.

```bash
modal run projects/triage_rl_qwen35/launch_modal.py::eval_triage --model Qwen/Qwen3.5-9B --tag base --split dev
modal run projects/triage_rl_qwen35/launch_modal.py::eval_triage --model Qwen/Qwen3.5-9B --tag base --split dev --control full-evidence
modal run projects/triage_rl_qwen35/launch_modal.py::train_sft
```

The main comparison is the released model, LoRA SFT (`configs/sft-qwen3.5-9b-triage-lora.yaml`) and SFT followed by multi-turn GRPO on the `alert_triage` environment (`configs/env-grpo-qwen3.5-9b-triage.yaml`, launched through `train_env_grpo.py`). The fixed-history offline recipe is an optional separate arm. Choose prompts, budgets and checkpoints on dev, freeze them, then run `--split final` once per checkpoint.

Run `test_halo_env.py` inside the Halo image to check reset, tool calls, and grading through the environment.

## HF Jobs pilot

`launch_hf_jobs_env_grpo.py` submits one H200 job for vLLM and one for the trainer in the same network group. Run the launcher with `huggingface_hub>=2.5.0` and a credential for HF Jobs and the private bucket. The launcher's docstring lists the files to stage under `--inputs`. Take the two Hopper kernel files from [Halo's gated delta backward fix](https://github.com/whitecircle/halo/commit/b88c7fa60f1c9958a4e78bf80882fd81fc4659d3).

The launcher saves adapters to the private bucket. Check the first two steps for parsed tool calls, rewards, and weight sync after an optimizer step before measuring the pilot against SFT.

## Stage 2 rules, fixed before any Stage 2 run

Both arms start from the Stage 1b recovery merge and see the pool's first 60 alerts in order, one alert a step, with saves at steps 20, 40 and 60. Arm A is supervised (`configs/sft-continuation-qwen3.5-9b-triage-lora.yaml`); Arm B is GRPO (`configs/env-grpo-qwen3.5-9b-triage.yaml`). Step 60 against step 60 is the exposure-matched comparison.

In training only, a dismissal whose valid citations cover no deciding set earns an objective of 0.0 (`credit_unsupported_dismissal: false`), and advantages are not rescaled (`scale_rewards: none`). The evaluator's grading does not change.

Each save is scored on dev at temperature 0.2 with seeds 42, 43 and 44 (291 rollouts) and once at temperature 0. A save is eligible when all of these hold:

- verified incident recall at the 50% review budget is at least 92/99;
- analyst workload is at most 211/291;
- no incident is dismissed;
- no conflict or unresolved case is dismissed at temperature 0, and at most one such rollout is at temperature 0.2. Every one is reported.

Eligible saves rank by recall, then strict benign dismissals, then lower workload.

A Stage 2 save replaces Stage 1b only if it is eligible and beats Stage 1b on strict pass in a paired test that respects dev's 24 alert groups: sum the per-rollout strict-pass differences (save minus Stage 1b) within each alert group, then run a sign-flip test on the group totals, exact over the groups whose total is not zero. The mean difference must be positive and the two-sided p-value at most 0.05/k, where k is the number of Stage 2 saves scored, extra training seeds included. A group-bootstrap interval is reported beside it. If no save clears the test, Stage 1b ships and Stage 2 is reported as no demonstrated lift, with the full-evidence, note-flip and general-capability comparisons.

### Amendment of 2026-12-06 on seeds 43 and 44

Made after the seed-42 results and before any other Stage 2 seed was trained. The rule above counts every scored save in k. Under it, GRPO step 60 (seed 42) passed with k = 6 (p = 0.0078 against 0.00833). Training seeds 43 and 44 are now run as a confirmatory replication and are not candidates: seed-42 GRPO step 60 is the sole Stage 2 candidate, so if Stage 2 is submitted it is that checkpoint and never one from seed 43 or 44, and the new saves do not enter k. Had they been counted, k would be 10 and the threshold 0.005, which the seed-42 result does not meet.

Only step 60 of each new seed is scored, for both arms, with the same dev protocol. Two checks are reported for each new seed, separately:

1. Lift: its GRPO step 60 is eligible under the rules above and its summed strict-pass difference from Stage 1b is positive.
2. RL over matched exposure: its GRPO step 60 has more strict passes than the same seed's supervised step 60. A tie fails.

Neither check uses a p-value cutoff. Each is a check of direction, because one seed's handful of nonzero alert groups cannot support a test of its own. If either check fails for either seed, the writeup's headline says which check did not replicate across training seeds, and the participant decides whether seed-42 GRPO step 60 or Stage 1b is submitted.

Each seed's per-group differences and eligibility are reported. A pooled sign-flip result, summing differences within each of the 24 alert groups across the three seeds and flipping each group once, is given as descriptive only.

The plan had the timed reproduce command come before extra seeds. That timing waits on publishing the checkpoint and on the organizers' answer, so the seeds run first.

The six-step sanity run on block A (`--block a --steps 6`) comes first. Its saved rollouts must show, in one step, a dismissal and a review with equal penalties and different rewards and advantages, and a nonzero policy gradient. If it shows neither by Dec 7 12:00 UTC, Arm B is dropped.

## Stage 2 results on dev

Dev has 97 cases; three evaluation seeds give 291 rollouts, 99 of them incidents. Stage 1b, the parent of both arms, passes 241 strictly, recalls 93 incidents, sends 210 rollouts to an analyst and flips 5 of 17 note pairs at temperature 0. `select_stage_two.py` applies the rules to the six seed-42 saves and `replicate_stage_two.py` applies the amendment.

| Save (training seed 42) | Recall of 99 | Strict passes of 291 | Workload of 291 | Note flips of 17 | Difference from Stage 1b | Nonzero groups | p |
|---|---|---|---|---|---|---|---|
| GRPO step 20 | 93 | 241 | 206 | 5 | 0 | 7 | 1.0 |
| GRPO step 40 | 94 | 253 | 199 | 3 | +12 | 8 | 0.094 |
| GRPO step 60 | 96 | 257 | 199 | 2 | +16 | 8 | 0.0078 |
| Supervised step 20 | 93 | 243 | 203 | 4 | +2 | 8 | 0.80 |
| Supervised step 40 | 95 | 242 | 204 | 2 | +1 | 10 | 1.0 |
| Supervised step 60 | 95 | 236 | 207 | 3 | -5 | 10 | 0.57 |

Every save is eligible. GRPO step 60 is the only one under the threshold of 0.05/6 = 0.00833, so it is the Stage 2 candidate. It is one training seed, and at k = 10 it would not pass.

The replication scored step 60 of training seeds 43 and 44:

| Training seed | GRPO strict passes | Difference from Stage 1b | Groups up : down | Supervised strict passes | Recall of 99 | Workload of 291 | HF Jobs trainer |
|---|---|---|---|---|---|---|---|
| 42 (candidate) | 257 | +16 | 8 : 0 | 236 | 96 | 199 | `6b14bcdbdccc34da94563659` |
| 43 | 254 | +13 | 8 : 2 | 234 | 94 | 200 | `6b15f09cdccc34da945bbdd1` |
| 44 | 250 | +9 | 8 : 3 | 235 | 94 | 200 | `6b15fc965f905d9800637421` |

A rerun of the recipe. `run_stage_two.sh 42`, the command the manifest names, ran once more from the published Stage 1b checkpoint on two H200s (HF Jobs trainer `6b17fd126c859043115066db`): 1,799 s from start to exit, of which 58 s were the download, the data build and the kernel overlay. Its step-60 adapter scores 253 strict passes of 291 on dev, +12 over Stage 1b, with 93 of 99 incidents recalled, a workload of 199 and no incident dismissed. It is the same seed as the candidate and not the same adapter: rollouts are sampled by the server, and 6 of the 291 rollouts change between pass and fail. The candidate stays the first seed-42 run.

Both replicates are eligible, with no incident, conflict or unresolved case dismissed at either temperature, and both pass the two checks: a positive difference from Stage 1b, and more strict passes than the same seed's supervised save. The supervised arm is below Stage 1b on strict passes in all three seeds. The pooled result over the 24 alert groups is +38 with 12 nonzero groups, two of them negative (-4 and -2), p = 0.029; it is descriptive, because the three seeds share one dev set. All three GRPO runs trained from project revision `00abd3a8`.

## Checks on the comparison

`analyze_stage_two.py` breaks the saved dev reports down by failure class, risk ordering, note flips and agreement across evaluation seeds.

Token caps. Stage 1b and the released model were first scored with 1,536 new tokens a reply and every Stage 2 save with 512. Stage 1b rescored at 512 gives the same 291 rows: disposition, strict pass, risk score, reward and tool calls all match. The tests above are unchanged.

Where the GRPO gain comes from. Most of it is benign alerts that Stage 1b sent to an analyst and GRPO dismisses with sufficient evidence: 12, 12 and 11 rollouts for training seeds 42, 43 and 44. Benign strict passes go from 74 of 105 to 86, 83 and 80. The supervised arm mostly moves strict passes to the right disposition with insufficient citations, 10 rollouts at seed 42.

Risk ordering. The chance that an incident's risk score is above a non-incident's is 0.953 for the released model, 0.993 for Stage 1b and 0.993, 0.988 and 0.988 for the three GRPO seeds.

Note pairs at temperature 0. Of 17 pairs, 10 notes argue for escalation and 7 for dismissal. Every flip lands on analyst review and none on dismissal. Stage 1b flips four benign cases from dismiss to review under a note arguing escalation, and one incident from escalate to review under a note arguing dismissal. GRPO seed 42 flips two benign cases and no incident; seeds 43 and 44 flip two benign cases and that one incident.

The released model with thinking on. One evaluation seed, with the cap raised to 4,096 tokens, so thinking and the cap change together. With tools, on the first case of each of the 24 alert groups, it passes 1 strictly and 9 when the last JSON object in the reply is graded; 15 final replies run to the cap. On the same cases and seed, the released model with thinking off passes 3, and Stage 1b and the candidate 22 each. The evaluator keeps no reasoning text from earlier tool turns in the conversation. With full evidence on all 97 cases it passes 55 strictly, the same count as with thinking off at that seed, and recall falls from 93.94% to 72.73%. Thinking off did not handicap the baseline here.

Timing from an empty cache. One dev seed on one B200, thinking off, batch 16, 1,536 new tokens (`launch_modal.py::eval_from_download`): the released model downloads in 15 s and loads and scores in 395 s; the candidate downloads from its HuggingFace repository in 72 s and loads and scores in 196 s. That is 11.3 minutes for the pair. Three seeds with one download a model project to about 31 minutes on dev, and the final split has 158 cases to dev's 97. Both runs reproduce the saved seed-42 rows exactly, 97 of 97 on disposition, strict pass, risk score and tool calls. For the candidate this compares 1,536 tokens with the saved 512, at that one seed.

The other GPU type. Every number here was measured on a B200. One dev seed (42) of the same evaluation on one H200, in the Hopper image with no kernel change, gave 26 of 97 strict passes for the released model and 82 of 97 for the candidate, where the B200 gave 20 and 85. The same evaluation seed draws different samples on the two GPU types: 5 of the candidate's 97 rows change between pass and fail, and 14 of the released model's. Loading and scoring took 965 s for the released model and 297 s for the candidate.

## Limitations

- With all the evidence placed in the prompt and no tools, the released model passes more rollouts strictly than any fine-tuned checkpoint: 165 of 291, against 135 for Stage 1b and 152, 158 and 152 for the GRPO seeds. That single-turn prompt is a format the fine-tuned models never trained on. Their failures there are benign alerts sent to review (85 for Stage 1b, 73 or 74 for GRPO), incidents sent to review (21 and 15 or 16) and right dispositions with insufficient citations; the released model's are benign alerts sent to review (66) and conflict cases escalated (35). The result here is tool-using triage under a three-call budget with thinking off, not better judgment over evidence already in hand.
- One incident got a softer disposition. Stage 1b escalated it with insufficient citations in all three rollouts; GRPO sends it to review in 3, 2 and 2 of 3 rollouts for seeds 42, 43 and 44. It is never dismissed and fails strict pass either way.
- All three training seeds are scored on one dev set of 24 alert groups, and the lift over Stage 1b shrinks from 16 to 13 to 9 strict passes. Seed 42 is the best of the three.
- The amendment on seeds 43 and 44 was made after the seed-42 results.
- The ratio of cited to retrieved evidence is not measured: the reports keep evidence IDs only for a sample of failures.
- The gold-replay control is not interpretable. After the reference tool calls are replayed, the released model answers with further tool calls every time and Stage 1b in 18.21% of rollouts.
