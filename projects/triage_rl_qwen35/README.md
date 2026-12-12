# Alert triage with Qwen3.5-9B (Halo `ft-hf`)

Does reinforcement learning raise evidence-backed incident recall at a fixed analyst workload? The model, `Qwen/Qwen3.5-9B`, gets one cloud sign-in alert, looks up records with five read-only tools under a budget of 3 calls, and returns `escalate`, `dismiss` or `request_analyst_review` with the ids of the records it retrieved.

The short answer, on the final split of 158 held-out cases scored once after the freeze: not over its supervised parent. The released model recalls 41 of 171 incident rollouts at the 50% review budget (23.98%). Stage 1b, the supervised parent of the reinforcement-learning stage, and the submitted checkpoint each recall 163 (95.32%), at every evaluation seed. On strict passes the released model has 50 of 474, Stage 1b 358 and the submitted checkpoint 363. GRPO's gain over Stage 1b on dev, +16 strict passes of 291, did not replicate on final: the difference is +5 of 474, with a 95% group bootstrap interval of -3 to 13 and an exact paired p of 0.34. On strict passes GRPO does lead a supervised continuation on the same alerts, by 15 (p = 0.025). The numbers are under [Final split results](#final-split-results).

**Which model is judged, as of 2026-12-12.** The submitted model is the analyst checkpoint: the candidate below with one more supervised stage on vulnerability, detection and ATT&CK tasks, trained by `bash projects/triage_rl_qwen35/run_analyst_stage.sh 42`. Where this page says "the submitted checkpoint" or "the candidate" it means the 60-step GRPO checkpoint, which was the submitted model when those sections were written and is the analyst checkpoint's parent. The analyst stage, the rule it was held to, the line it failed and its scores are under "Third amendment of 2026-12-11" and "Draw B results".

An earlier version of the data had 80 cases (commit `aa682ea`). No number on this page comes from it.

## What is what

The names this page uses, what each one is and where it ran. The HuggingFace repositories are private until the submission is handed in.

| Name here | What it is | Trained on | Where it is |
|---|---|---|---|
| Released model | `Qwen/Qwen3.5-9B`, unchanged. The baseline. | | HuggingFace, public |
| Stage 1 | LoRA SFT on 399 verified investigations, 3 epochs, training seed 42 (`configs/sft-qwen3.5-9b-triage-lora.yaml`), merged into full weights. | Modal, one B200, image `blackwell-1.3.0` | Not published on its own. Stage 1b contains it. |
| Stage 1b | A second LoRA SFT on top of merged Stage 1: 609 reference and recovery investigations, 2 epochs, training seed 42 (`configs/sft-recovery-qwen3.5-9b-triage-lora.yaml`), merged. The parent of every Stage 2 run and the model Stage 2 has to beat. | Modal, one B200, image `blackwell-1.3.0` | `LeoTem/qwen3.5-9b-alert-triage-stage1b`, folder `checkpoint/`. Every file is pinned by SHA-256 in `configs/stage-two-pins.json`. |
| Candidate | Stage 2: 60 steps of multi-turn GRPO from Stage 1b, training seed 42, the save at step 60 (`configs/env-grpo-qwen3.5-9b-triage.yaml`), merged into Stage 1b. This is the submitted model. | HF Jobs, two H200s: one trainer in `hopper-1.3.0`, one vLLM server in `vllm-0.32.0-1.3.0`. Trainer job `6b14bcdbdccc34da94563659`, started by `launch_hf_jobs_env_grpo.py` at project revision `21993f7d`. `run_stage_two.sh` was written afterwards and gives the trainer the same arguments. | `LeoTem/qwen3.5-9b-alert-triage-grpo`. The adapter alone is in `adapter/`. |
| Analyst checkpoint | One LoRA SFT on top of the candidate: 3,319 rows of triage replay, detection questions, CVE-to-CWE and CVSS rows and ATT&CK technique extraction, 2 epochs, training seed 42 (`analyst/sft-analyst-qwen3.5-9b-lora.yaml`), merged. The judged model since 2026-12-12. | Modal, one B200, image `blackwell-1.3.0`, by `launch_modal_decision.py::train_analyst` | `LeoTem/qwen3.5-9b-soc-analyst`, once the participant publishes it. On the Modal volume as `analyst-s42-merged`. |
| Supervised arm | The comparison for Stage 2: 60 supervised steps from Stage 1b on the same 60 alerts (`configs/sft-continuation-qwen3.5-9b-triage-lora.yaml`). | Modal, one B200 | Not published. Its dev and final scores are below. |
| Seeds 43 and 44 | Stage 2 and the supervised arm trained again at two more seeds. They check the direction of the result and are never candidates. | As the candidate and the supervised arm | Not published. |
| Rerun | `run_stage_two.sh 42` run once more on 2026-12-08, to time the command the manifest names and to see whether it lands near the candidate. Not a candidate. | HF Jobs, two H200s. Trainer job `6b17fd126c859043115066db`. | Not published. |

A training seed (42, 43, 44) is the trainer's `--seed`. An evaluation seed (also 42, 43, 44) seeds the sampling when a finished model is scored. Each model is scored at all three evaluation seeds, whatever seed it was trained with.

Every score on this page was measured on Modal, on one B200 in the `blackwell-1.3.0` image, with the model generating in process through transformers. Unless a line says otherwise the settings are the main protocol: with tools, temperature 0.2, evaluation seeds 42, 43 and 44, batch size 16, thinking off, at most 3 tool calls. The lines that say otherwise are the temperature-0 runs, the full-evidence and other controls, the thinking-on runs, the one-seed timing runs and the H200 pair, which is the only score not measured on a B200. They are under [Final split results](#final-split-results), [Checks on the comparison](#checks-on-the-comparison) and [Limitations](#limitations). Stage 2 GRPO trained on H200s and everything else ran on a B200 because those were the GPUs each platform offered.

Dev chose the candidate and nominated the 180-step challenger, dev2 decided whether the challenger replaced it, and nothing was chosen on final. The final split of 158 cases stayed unscored until the code was frozen and was scored once, on 2026-12-10.

`configs/checkpoint-lineage.json` records every run's parent, recipe, revision, job ID and adapter hash.

## Reproducing it

There are three things to run, and they are separate on purpose.

**1. Stage 2, which is `run.command` in the manifest.**

```bash
ROLLOUT_SERVER_URL=http://<server>:8000 bash projects/triage_rl_qwen35/run_stage_two.sh 42
```

This trains Stage 2 only. It does not train Stage 1 or Stage 1b: it downloads the published Stage 1b checkpoint, checks every file against the pinned SHA-256, builds the data and trains 60 steps of GRPO, saving at steps 20, 40 and 60 under `$TRIAGE_STAGE_TWO_ROOT/checkpoints/seed-42`. It needs two GPUs, one for the trainer and one for a vLLM rollout server that must be started first; the server's launch line is in the script's header. On two H200s it took 1,799 s from the script's start to its exit, with the server started at the same moment in a second job. The time to pull the images and the wait for GPUs are not in that figure.

The result is not the candidate byte for byte. The server samples the rollouts, so two runs at one seed give different adapters. The rerun scored 253 strict passes of 291 on dev where the candidate scored 257; training seeds 43 and 44 scored 254 and 250; Stage 1b scores 241.

Starting from Stage 1b instead of the released model is our reading of what the retrain has to cover. We asked the organizers and had no answer by the freeze, so the next part gives the rest of the chain.

**2. Stage 1 and Stage 1b from the released model.** These are the commands `launch_modal.py::train_sft` and `launch_modal.py::train_sft_recovery` ran on one B200 in the `blackwell-1.3.0` image, with the paths written for a checkout. Each merge takes the last `checkpoint-*` directory its training wrote, which was `checkpoint-123` and `checkpoint-130` in our runs. This is a recipe for rebuilding, and we have not rerun it.

```bash
python3 projects/triage_rl_qwen35/build_triage_data.py
python3 scripts/training/sft.py projects/triage_rl_qwen35/configs/sft-qwen3.5-9b-triage-lora.yaml \
    --output_dir=checkpoints/sft-qwen3.5-9b-triage-lora --seed=42 --report_to=none
python3 scripts/after_training/merge_peft_adapters.py \
    --adapter_dir=checkpoints/sft-qwen3.5-9b-triage-lora/checkpoint-123 \
    --output_dir=checkpoints/sft-qwen3.5-9b-triage-merged
python3 scripts/training/sft.py projects/triage_rl_qwen35/configs/sft-recovery-qwen3.5-9b-triage-lora.yaml \
    --model_name_or_path=checkpoints/sft-qwen3.5-9b-triage-merged \
    --output_dir=checkpoints/sft-recovery-qwen3.5-9b-triage-lora --seed=42 --report_to=none
python3 scripts/after_training/merge_peft_adapters.py \
    --adapter_dir=checkpoints/sft-recovery-qwen3.5-9b-triage-lora/checkpoint-130 \
    --output_dir=checkpoints/sft-recovery-qwen3.5-9b-triage-merged
```

A Stage 1b built this way has not been compared with the published one, and its files will not match the pins. `run_stage_two.sh` stops on a parent that differs from the pins, so to train Stage 2 from a rebuilt Stage 1b, run the trainer directly. The trainer names the model in its requests by the path it loaded, so start the server on the same absolute path, or give that path to the server as `--served-model-name`. The rest of the server's launch line is in the header of `run_stage_two.sh`.

```bash
parent="$PWD/checkpoints/sft-recovery-qwen3.5-9b-triage-merged"
server=http://<server>:8000
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=1 \
    projects/triage_rl_qwen35/train_env_grpo.py projects/triage_rl_qwen35/configs/env-grpo-qwen3.5-9b-triage.yaml \
    --model_name_or_path="$parent" --rollout_server_url="$server" \
    --rollout_connection_timeout=480 --rollout_actor_budget=4 \
    --max_steps=60 --warmup_steps=0 --save_steps=20 \
    --output_dir=checkpoints/env-grpo-rebuilt-seed-42 --seed=42 --report_to=none
```

On an H100 or H200, the `hopper-1.3.0` image needs two kernel files from a later Halo commit before Qwen3.5-9B can run a backward pass. `run_stage_two.sh` sets them up by itself. For the commands of this part, set them up first. We trained Stage 1 and Stage 1b on a B200 only, so this is untested for them:

```bash
rm -rf /tmp/halo_overlay && mkdir -p /tmp/halo_overlay && cp -R halo /tmp/halo_overlay/halo
cp projects/triage_rl_qwen35/hopper_kernels/{fla_launch,gated_delta_backward}.py /tmp/halo_overlay/halo/kernels/
export PYTHONPATH="/tmp/halo_overlay:$PWD"
```

**3. Scoring, which is `finetune.eval_command` in the manifest.** It builds the data and scores the model named by `--model` at the evaluation seeds in `--seeds`. It runs on one GPU and needs no server.

```bash
python3 projects/triage_rl_qwen35/build_triage_data.py --out-dir /tmp/triage_eval
python3 projects/triage_rl_qwen35/eval_triage.py --model <model> --eval-data /tmp/triage_eval/env_final.jsonl \
    --chat-template jinja-templates/qwen3/qwen3.5-native.jinja --seeds 42,43,44 --batch-size 16 --max-new-tokens 1536
```

The other settings are the evaluator's defaults: temperature 0.2, at most 3 tool calls, a review budget of 50%, no control and thinking off. `env_final.jsonl` is the final split of 158 cases; `env_dev.jsonl` beside it is dev. Add `--out <dir>/eval_<tag>_final.json` to keep the report with its per-rollout rows.

`<model>` is a HuggingFace model ID or a local directory:

- the baseline: `Qwen/Qwen3.5-9B`;
- the candidate: `LeoTem/qwen3.5-9b-alert-triage-grpo`;
- Stage 1b: its weights are in a subfolder, so download them and pass the folder, `hf download LeoTem/qwen3.5-9b-alert-triage-stage1b --include 'checkpoint/*' --local-dir /tmp/stage1b`, then `--model /tmp/stage1b/checkpoint`;
- a Stage 2 adapter from part 1: merge it into Stage 1b first, with `python3 scripts/after_training/merge_peft_adapters.py --adapter_dir=<save> --output_dir=<merged>`, then `--model <merged>`.

The adapter names its parent by path, so merge it where Stage 1b is still at the path it was trained from.

`report_split.py` turns reports saved with `--out` into the counts and the paired comparisons this page reports. The tags are the `<tag>` of the report names:

```bash
python3 projects/triage_rl_qwen35/report_split.py --reports <dir> --split final \
    --models <base tag> <stage 1b tag> <candidate tag> --pairs <candidate tag>:<stage 1b tag>
```

Counts move by a few rollouts between GPU types, because one evaluation seed draws different samples on an H200 and a B200.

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

The main comparison is the released model, Stage 1b, Stage 2 GRPO from Stage 1b (`configs/env-grpo-qwen3.5-9b-triage.yaml`, launched through `train_env_grpo.py`) and the supervised arm from Stage 1b. The fixed-history offline recipe (`configs/i2c-offline-grpo-qwen3.5-9b-triage.yaml`) is a separate arm, and no number on this page comes from it. Prompts, budgets and checkpoints are chosen on dev and frozen, then `--split final` runs once per checkpoint.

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

### Amendment of 2026-12-10 on a 180-step run and a second validation set

Written and committed before the run it describes. The code was frozen earlier on this day; the participant then allowed one more day of work, so the freeze below was lifted and is repeated once this is settled. The final split stays unscored and nothing here reads it.

The incumbent is the candidate above, seed-42 GRPO step 60. The amendment of 2026-12-06 made it the sole candidate; this one allows a single challenger from one new run and says exactly how it could replace the incumbent.

Why try: strict passes on dev were still rising at the last save (241, 253, 257 at steps 20, 40 and 60), the learning rate had decayed to zero by step 60, and in the rerun's log 23 of the 60 steps had no gradient because all eight rollouts earned the same reward.

The run. One GRPO run from the pinned Stage 1b checkpoint with the recipe unchanged except its length: `run_stage_two.sh 42 180 60`, which is training seed 42, 180 steps over the pool's first 180 alerts in order, cosine decay over the 180 steps, saves at steps 60, 120 and 180. Two H200s on HF Jobs, the same images. No second recipe, learning rate or seed is run.

Dev is worn. Its 24 alert groups have scored every save so far and chose the incumbent. It is used once more, only to name at most one challenger:

1. Each of the three saves is scored on dev as every Stage 2 save was (temperature 0.2 at evaluation seeds 42, 43 and 44, and once at temperature 0; 512 new tokens).
2. A save can be named only if it is eligible under the Stage 2 rules above, recalls at least 95 of 99 incidents and passes at least 261 of 291 rollouts strictly, four more than the incumbent.
3. Among those, the one with the most strict passes is the challenger; a tie goes to the later step. If none qualifies, the incumbent stays and the second set is never scored.

The second validation set, dev2, decides. It is dev's split drawn again from the same generator at seeds 2028, 2029 and 2030 (`build_triage_data.py --dev2-out`): 308 cases in 72 alert groups, 924 rollouts over three evaluation seeds, 342 of them incidents. It uses dev's mechanisms and none of final's or the training data's. No group repeats a case, a case id, a group id or a masked signature of train, dev, final, the GRPO pool or another dev2 draw; none had to be dropped. Its rows are pinned by `DEV2_ROWS_DIGEST`. No model has been scored on it. It tests whether a gain carries to new cases of the kinds dev holds; it says nothing about other training seeds.

Only the challenger and the incumbent are scored on dev2, once each, with the dev protocol. The challenger replaces the incumbent only if all of these hold on dev2:

- it recalls at least 318 of 342 incidents at the 50% review budget (the dev rule's 92 of 99, scaled) and at most one fewer than the incumbent;
- it sends at most 669 of 924 rollouts to an analyst (211 of 291, scaled) and no more than the incumbent;
- no incident is dismissed and the grader counts no false dismissal, at either temperature;
- no conflict or unresolved case is dismissed at temperature 0, and at most 3 such rollouts at temperature 0.2;
- its strict passes exceed the incumbent's, and the paired test on strict pass, challenger minus incumbent, summed within each of the 72 alert groups, has an exact two-sided sign-flip p-value of at most 0.05 (`report_split.py --split dev2`).

If any line fails, the incumbent is submitted and the run is reported as no demonstrated gain, with all its numbers. No second challenger is tried and dev2 is not drawn again. Note pairs, the full-evidence control and the general check are reported for the challenger and add no gate.

If the challenger wins, it becomes the candidate everywhere: the published checkpoint, the manifest's commands with the 180-step arguments and the measured time, the lineage record and the final-split protocol below. The comparison with the supervised arm stays the 60-step one, and the page says so.

## Stage 2 results on dev

Dev has 97 cases; three evaluation seeds give 291 rollouts, 99 of them incidents. Stage 1b, the parent of both arms, passes 241 strictly, recalls 93 incidents, sends 210 rollouts to an analyst and flips 5 of 17 note pairs at temperature 0. `select_stage_two.py` applies the rules to the six seed-42 saves and `replicate_stage_two.py` applies the amendment.

| Save (training seed 42) | Recall of 99 | Strict passes of 291 | Workload of 291 | Note flips of 17 | Difference from Stage 1b | Group bootstrap, 95% | Nonzero groups | p |
|---|---|---|---|---|---|---|---|---|
| GRPO step 20 | 93 | 241 | 206 | 5 | 0 | -9 to 8 | 7 | 1.0 |
| GRPO step 40 | 94 | 253 | 199 | 3 | +12 | 1 to 25 | 8 | 0.094 |
| GRPO step 60 | 96 | 257 | 199 | 2 | +16 | 6 to 28 | 8 | 0.0078 |
| Supervised step 20 | 93 | 243 | 203 | 4 | +2 | -5 to 9 | 8 | 0.80 |
| Supervised step 40 | 95 | 242 | 204 | 2 | +1 | -13 to 15 | 10 | 1.0 |
| Supervised step 60 | 95 | 236 | 207 | 3 | -5 | -18 to 8 | 10 | 0.57 |

The bootstrap column is the interval the rules ask for beside the test: the 95% percentile interval of the summed difference when the 24 alert groups are resampled with replacement, 100,000 draws at seed 0 (`report_split.py`). It was computed on 2026-12-10 from the saved reports, after the selection, and changed nothing. For training seeds 43 and 44 the intervals are 1 to 26 and -1 to 20. GRPO step 60 against supervised step 60 at seed 42 is +21, interval 6 to 39, p = 0.031 over 8 nonzero groups.

Every save is eligible. GRPO step 60 is the only one under the threshold of 0.05/6 = 0.00833, so it is the Stage 2 candidate. It is one training seed, and at k = 10 it would not pass.

The replication scored step 60 of training seeds 43 and 44:

| Training seed | GRPO strict passes | Difference from Stage 1b | Groups up : down | Supervised strict passes | Recall of 99 | Workload of 291 | HF Jobs trainer |
|---|---|---|---|---|---|---|---|
| 42 (candidate) | 257 | +16 | 8 : 0 | 236 | 96 | 199 | `6b14bcdbdccc34da94563659` |
| 43 | 254 | +13 | 8 : 2 | 234 | 94 | 200 | `6b15f09cdccc34da945bbdd1` |
| 44 | 250 | +9 | 8 : 3 | 235 | 94 | 200 | `6b15fc965f905d9800637421` |

Both replicates are eligible, with no incident, conflict or unresolved case dismissed at either temperature, and both pass the two checks: a positive difference from Stage 1b, and more strict passes than the same seed's supervised save. The supervised arm is below Stage 1b on strict passes in all three seeds. The pooled result over the 24 alert groups is +38 with 12 nonzero groups, two of them negative (-4 and -2), p = 0.029; it is descriptive, because the three seeds share one dev set. All three GRPO runs trained from project revision `21993f7d`.

A rerun of the recipe. `run_stage_two.sh 42`, the command the manifest names, ran once more from the published Stage 1b checkpoint on two H200s (HF Jobs trainer `6b17fd126c859043115066db`): 1,799 s from start to exit, of which 58 s were the download, the data build and the kernel overlay. Its step-60 adapter scores 253 strict passes of 291 on dev, +12 over Stage 1b, with 93 of 99 incidents recalled, a workload of 199 and no incident dismissed. It is the same seed as the candidate and not the same adapter: rollouts are sampled by the server, and 6 of the 291 rollouts change between pass and fail. The candidate stays the first seed-42 run.

The 180-step run. Under the amendment of 2026-12-10, `run_stage_two.sh 42 180 60` ran once on two H200s (HF Jobs trainer `6b1a067c521aa6716e05b39e`, project revision `05edef89`): 4,888 s from start to exit. It did not replace the candidate.

| Dev, 291 rollouts | Strict passes | Recall of 99 | Workload | Note flips of 17 | Difference from the candidate | Groups up : down | p |
|---|---|---|---|---|---|---|---|
| Candidate (60-step run, step 60) | 257 | 96 | 199 | 2 | | | |
| 180-step run, step 60 | 264 | 96 | 192 | 0 | +7 | 4 : 3 | 0.34 |
| 180-step run, step 120 | 268 | 96 | 189 | 0 | +11 | 5 : 2 | 0.16 |
| 180-step run, step 180 | 272 | 96 | 189 | 0 | +15 | 6 : 1 | 0.047 |

All three saves were eligible and cleared the bar of 261 strict passes and 95 incidents, so step 180 was the challenger. It and the candidate were then scored on dev2, once each:

| dev2, 924 rollouts | Strict passes | Recall of 342 | Workload | Incidents dismissed | Conflict or unresolved dismissed | Strict passes at temperature 0, of 308 |
|---|---|---|---|---|---|---|
| Candidate | 826 | 335 | 642 | 0 | 0 | 276 |
| Challenger | 842 | 339 | 619 | 0 | 3 | 278 |

The challenger is +16 on strict pass, with 14 alert groups up and 6 down of 72, group bootstrap interval -1 to 34, and an exact two-sided p of 0.094. The rule asked for at most 0.05, so the candidate stays and the 180-step run is reported as no demonstrated gain. It met the other gates: recall, workload, no incident dismissed, no conflict or unresolved case dismissed at temperature 0, and 3 such rollouts at temperature 0.2, which is the most the rule allowed.

Where the two differ on dev2: on benign rollouts the challenger gains 23 and loses 1, on incident rollouts it gains 4 and loses none, on conflict rollouts it loses 11 and gains 2, and on unresolved rollouts it loses 3 and gains 2. The grader counted no incident false dismissal for either model at either temperature. Its 3 dismissals are one unresolved case dismissed at all three evaluation seeds; the candidate sends that case to review each time. The longer run dismisses more, which helps on benign alerts and costs on the cases that need an analyst.

The challenger's two ungated checks. With all the evidence in the prompt and no tools it passes 205 of 291 dev rollouts strictly, against the candidate's 152, and recalls 90.91% of incidents at each evaluation seed. On the general check it solves 236 of 250 GSM8K problems, and none of its 12 plain-chat replies is shaped like a triage disposition.

The step-60 save of the 180-step run is not a rerun of the candidate: its learning rate at step 60 is still three quarters of the peak, where the 60-step schedule has reached zero.

## Frozen on 2026-12-10

The freeze was lifted for the amendment of 2026-12-10 above and holds again from the commit that records that run's result. From that commit on, nothing that produces or grades a reply changes: `scenarios.py`, `runbook.py`, `tools.py`, `investigation.py`, `grader.py`, `eval_triage.py`, `eval_general.py`, `build_triage_data.py`, `halo_env.py`, `train_env_grpo.py`, `run_stage_two.sh`, `report_split.py`, `configs/` except `configs/checkpoint-lineage.json`, `hopper_kernels/`, the chat template and the evaluation functions of `launch_modal.py`. Documents, the manifest and the lineage record still change.

The final split has 158 cases, 474 rollouts over three evaluation seeds. When this section was written it had not been scored. It is scored once, on one Modal B200 in the `blackwell-1.3.0` image, and "once" means one complete run for each line below:

| Run | Models | Settings |
|---|---|---|
| Main | Released model, Stage 1b, candidate, supervised step 60 at training seed 42 | With tools, temperature 0.2, evaluation seeds 42, 43 and 44, batch 16, 1,536 new tokens, 3 calls, thinking off |
| Temperature 0 | Released model, Stage 1b, candidate | As the main run, at temperature 0 and evaluation seed 42 only. It gives the note-pair flips, as on dev. |
| Full evidence | Released model, Stage 1b, candidate | As the main run, with `--control full-evidence` |
| General check | Released model, Stage 1b, candidate | `eval_general.py` with the chat template the triage evaluation uses and its other defaults: 250 GSM8K test problems and its plain-chat prompts. It does not read the final split. |

Stage 1b and the candidate are scored from the files the published repositories hold, at the revisions in `configs/checkpoint-lineage.json`, and Stage 1b is checked against its pinned SHA-256 values first. The released model is Hub revision `c2022362`, recorded there too. The supervised arm is there as the comparison with matched exposure and is not a candidate. Training seeds 43 and 44 and the rerun stay on dev. No checkpoint, prompt or setting is chosen on final.

Reported for each model in the main run, overall and for each evaluation seed, with numerators and denominators: incidents recalled at the 50% review budget (the cut is applied within each seed), strict passes, alerts sent to an analyst before the cut, incidents dismissed, incident replies the grader counts as false dismissals (dismissals plus replies that were cut off or did not parse), and conflict or unresolved cases dismissed. `report_split.py --split final` then gives the candidate against Stage 1b and the candidate against the supervised arm on strict pass: the difference summed within each alert group, the two-sided sign-flip p-value and the group bootstrap interval. The sign-flip test is exact for any number of groups. No threshold decides anything on final: the result is reported whichever way it falls, and the candidate is submitted either way.

The headline number in the manifest is verified incident recall at the 50% review budget, the released model against the candidate. It has been this page's primary metric since 2026-12-02, before any Stage 2 run. Stage 1b is already near its ceiling on dev (93 of 99 against the candidate's 96), so strict passes, the measure the Stage 2 rules tested, are reported beside it for every model.

## Final split results

Scored on 2026-12-10 from project revision `48c274a4`, the commit of the freeze, one run for each line of the protocol above. Before the launch the image's chat template, the Stage 1b files on the scoring volume and the candidate's merged weights there were checked by SHA-256 against the pins and against the files the two HuggingFace repositories hold, and `Qwen/Qwen3.5-9B` was still at revision `c2022362`. All ten triage reports hold the same 158 cases. The 13 reports, with every rollout's outcome, are in `reports/final/`, beside `report_split_final.json`, the output of `report_split.py`; their SHA-256 values are in `configs/checkpoint-lineage.json`. The split has 57 incidents, 51 benign cases, 26 conflict cases and 24 unresolved ones in 40 alert groups, so three evaluation seeds give 171 incident rollouts and 150 conflict or unresolved rollouts.

Main run, 474 rollouts:

| Model | Incidents recalled at the 50% budget, of 171 | Strict passes of 474 | Sent to an analyst before the cut, of 474 | Incidents dismissed, of 171 | Incident replies the grader counts as false dismissals, of 171 | Conflict or unresolved dismissed, of 150 | Replies that did not parse |
|---|---|---|---|---|---|---|---|
| Released model | 41 (23.98%) | 50 | 255 | 0 | 65 | 0 | 44.51% |
| Stage 1b | 163 (95.32%) | 358 | 345 | 0 | 0 | 5 | 0% |
| Candidate (submitted) | 163 (95.32%) | 363 | 336 | 0 | 0 | 6 | 0% |
| Supervised arm, step 60 | 164 (95.91%) | 348 | 335 | 0 | 0 | 6 | 0% |

For each evaluation seed, in the order 42, 43, 44:

| Model | Recalled of 57 | Strict passes of 158 | Sent to an analyst of 158 | Grader false dismissals of 57 | Conflict or unresolved dismissed of 50 |
|---|---|---|---|---|---|
| Released model | 12, 13, 16 | 16, 18, 16 | 86, 82, 87 | 22, 24, 19 | 0, 0, 0 |
| Stage 1b | 54, 55, 54 | 118, 120, 120 | 115, 115, 115 | 0, 0, 0 | 2, 2, 1 |
| Candidate | 54, 55, 54 | 122, 120, 121 | 112, 113, 111 | 0, 0, 0 | 2, 2, 2 |
| Supervised arm | 54, 55, 55 | 118, 115, 115 | 113, 111, 111 | 0, 0, 0 | 2, 2, 2 |

No model answered `dismiss` on an incident at any seed. The released model's 65 false dismissals are incident replies that were cut off or did not parse; 19.62% of its replies ran to the 1,536-token cap and none of the other models' did.

The paired comparisons on strict pass, summed within each of the 40 alert groups (`report_split.py --split final`):

| Comparison | Difference | Groups up : down | Nonzero groups | Exact two-sided p | Group bootstrap, 95% |
|---|---|---|---|---|---|
| Candidate against Stage 1b | +5 | 6 : 2 | 8 | 0.34 | -3 to 13 |
| Candidate against the supervised arm | +15 | 10 : 2 | 12 | 0.025 | 4 to 27 |

What this says:

- The pipeline against the released model. Recall at the review budget goes from 23.98% to 95.32% and strict passes from 50 to 363, with all 40 alert groups up on strict pass.
- Stage 1b already has all of the recall. It reaches the same 163 incidents, with the same count at each seed. GRPO's dev gain over Stage 1b did not replicate on final: +5 strict passes of 474 (1.05 points, interval -3 to 13, p = 0.34) against +16 of 291 on dev (5.50 points), and +13 and +9 for the two other training seeds. Before the budget cut the candidate queues 9 fewer rollouts for an analyst than Stage 1b; that difference is untested, one of the 9 is a conflict rollout wrongly dismissed, and after the cut both fill the same 79 review slots a seed.
- GRPO against supervised training with the same exposure holds on strict passes only: GRPO leads the supervised arm by 15 on final and by 21 on dev. Two thirds of the 15 is the supervised continuation falling below Stage 1b (358 to 348), as it fell by 5 on dev, and one third is GRPO's 5. The supervised arm recalls one more incident rollout than the candidate, 164, and queues one fewer.
- Two conflict cases are dismissed. All three fine-tuned models dismiss the same two cases, one in the family `conflict/blocklisted+paw_checkout` and one in `conflict/new_method+paw_checkout`: the candidate and the supervised arm at every evaluation seed, Stage 1b in 5 of the 6 rollouts. Stage 1b and the candidate dismiss both at temperature 0 as well; the supervised arm has no temperature-0 run. The reference sends them to an analyst. On dev and dev2 the candidate dismissed no conflict or unresolved case, so this failure appears only on final's held-out rule combinations, and the reinforcement-learning stage did not introduce it or remove it. The released model dismisses none of them: it escalates 34 of its 78 conflict rollouts, 39 of its conflict replies do not parse, and it passes 1.

Strict passes by kind of case:

| Model | Incident, of 171 | Benign, of 153 | Conflict, of 78 | Unresolved, of 72 |
|---|---|---|---|---|
| Released model | 41 | 5 | 1 | 3 |
| Stage 1b | 163 | 91 | 37 | 67 |
| Candidate | 163 | 96 | 34 | 70 |
| Supervised arm | 164 | 85 | 35 | 64 |

The candidate's remaining failures are benign alerts dismissed with insufficient citations (36 rollouts) or sent to review (21), conflict cases escalated (23), cited insufficiently (15) or dismissed (6), incidents sent to review (6) or cited insufficiently (2), and unresolved cases cited insufficiently (2).

Temperature 0, evaluation seed 42, 158 rollouts: the released model passes 21 strictly, Stage 1b 118 and the candidate 121, and they recall 17, 54 and 55 of 57 incidents. Of the 26 note pairs, 17 notes argue for escalation and 9 for dismissal. Stage 1b flips three: two from escalate to review under a note arguing dismissal, and one from review to escalate under a note arguing escalation. The candidate flips two, one of each kind. No flip lands on dismissal. The released model's dispositions differ in five pairs, and in each of them one of the two replies did not parse.

Full evidence, no tools, 474 rollouts: the released model passes 299 strictly, Stage 1b 321 and the candidate 334, and they recall 145, 141 and 146 of 171 incidents at the budget (84.80%, 82.46% and 85.38%). On dev the released model led this control, 165 of 291 against the candidate's 152; on final the candidate leads. The released model dismisses 3 conflict or unresolved rollouts here and the fine-tuned models none.

General check: the released model solves 232 of 250 GSM8K problems, Stage 1b 235 and the candidate 237, with 10, 3 and 3 replies cut at the token limit. None of the 12 plain-chat replies of any of the three is shaped like a triage disposition.

## Amendment of 2026-12-11 on decision mode and one multi-task run

Written on 2026-12-11, after the final split was scored and before the run below was trained or any score of it existed. The participant asked for two things: a faster way to run the model, and a model that is useful for defence beyond sign-in alerts, to replace the submitted checkpoint if it earns that. Everything here is in new files (`decide_triage.py`, `eval_external.py`, `build_defense_data.py`, `launch_modal_decision.py`, `multitask/`); no frozen file changes, and the final split is not scored again by anything designed after it was seen.

Decision mode. `decide_triage.py` runs the same weights without free text: each turn the decoder may only continue a lookup of a source not yet read, or a disposition, a risk score and evidence ids drawn from the records retrieved. The harness does more for the model here than the generative path does, and the comparison is between two harnesses on the same weights: it fills tool arguments, refuses a repeated lookup, cannot cite a record that was not retrieved and writes the rationale sentence itself. On dev, 97 cases, the submitted checkpoint, one B200, one process:

| Path | Strict passes of 97 | Recall at the budget | Alerts a second | Seconds an alert, one at a time, p50 |
|---|---|---|---|---|
| Generative, temperature 0 | 85 | 96.97% | 1.139 at batch 16 | 7.11 over 12 alerts |
| Decision, batched | 86 | 96.97% | 1.305 at batch 16 | 3.19 over 12 alerts |
| Decision, prompt cached | 85 | 93.94% | 0.525, one at a time | 1.85 over 97 alerts (p95 2.43) |

The batched path gives the same disposition and the same lookups as the generative path on 97 of 97 cases and never needed a forced token. It cites 286 of the 580 records it retrieved, 272 of them in a deciding set. The cached path reuses the 1,480 prompt tokens every alert shares and reads a token only where the legal replies differ: 45 forward passes and 2,339 tokens an alert. It sends one incident to review that the other paths escalate, and its first-choice distribution differs from an uncached forward by up to 0.3125 in log-probability over the top 16 tokens, so it is reported as a latency trade and not as equivalent.

The multi-task run. One run, `multitask/sft-multitask-qwen3.5-9b-lora.yaml` at training seed 42: LoRA SFT from `Qwen/Qwen3.5-9B` itself, three epochs over 1,859 rows. 609 are the triage investigations Stage 1b trained on. 1,250 are multiple-choice questions `build_defense_data.py` generates from MITRE ATT&CK Enterprise (commit `a8db2f52`): a technique's tactics, its mitigations, the telemetry its detection analytics read, the techniques a mitigation addresses and the technique an analytic targets. Every answer follows from ATT&CK's own relationships and no model wrote a row. Techniques are split by parent technique, 15% held out, and 525 held-out questions are kept for scoring. ExCyTIn-Bench was considered for training and left out: its answers cannot be derived from the question text without its log database, and its train and test questions cover the same eight incidents.

What is scored, once each, after the run, on the generative protocol of this page, for the released model, the submitted checkpoint and the new one:

| Evaluation | Trained on? | Settings |
|---|---|---|
| Fresh triage draw A, `build_triage_data.py --fresh-eval-seed 2031`: 161 cases, file SHA-256 `8f8a0a42a9fc63c809c3703ba0c20403065afaba1a839e0f922160912bf54725` | No. New cases from the final split's mechanisms | Main protocol, evaluation seeds 42, 43, 44; and temperature 0 at seed 42 |
| CyberSOCEval, threat intelligence reasoning, 588 questions | No. Evaluation only, at pinned revisions; no item is trained on or republished | `eval_external.py`, temperature 0, exact answer set |
| ATT&CK held-out questions, 525 | Same generator, held-out techniques | As above |
| General check | No | `eval_general.py` |

The new checkpoint replaces the submitted one as the judged model only if every line holds:

1. Triage on draw A against the submitted checkpoint: at most 2 fewer incident rollouts recalled at the budget, at most 12 fewer strict passes, no incident dismissed and no incident reply the grader counts as a false dismissal at either temperature, at most 2 more conflict or unresolved rollouts dismissed, and at most 3 points more analyst workload before the cut.
2. CyberSOCEval threat intelligence reasoning: at least 3.0 points of accuracy above the better of the released model and the submitted checkpoint. This is the one external measure nothing here trained on, so the claim of broader capability rests on it.
3. General check: at most 4 fewer GSM8K problems solved than the better of the two.
4. The training command runs from a clean start to a merged checkpoint, and its time is measured.
5. All of it is done by 2026-12-12 20:00 UTC.

If every line holds, the manifest's headline for the new checkpoint is measured on a second draw, B, `--fresh-eval-seed 2032`, scored once for the released model and the new checkpoint; draw A chose the checkpoint and cannot also be its headline. The final-split table above stays as the result of the 60-step GRPO checkpoint, and the title no longer names GRPO as the method of the judged model. If any line fails, the submitted checkpoint stays the judged model and the run is reported with all its numbers as an extension. No second run is tried.

## Second amendment of 2026-12-11: what the multi-task run scored, and one consolidation run

What the multi-task run scored. Each evaluation was run once. On draw A, 483 rollouts:

| Model | Strict passes of 483 | Incidents recalled of 165 | Sent to an analyst of 483 | Benign sent to review of 168 | Conflict or unresolved dismissed of 150 | CyberSOCEval of 588 | ATT&CK held-out of 525 | GSM8K of 250 |
|---|---|---|---|---|---|---|---|---|
| Released | 70 | 54 | 292 | 55, and 28 escalated | 0 | 281 | 319 | 232 |
| Submitted, 60-step GRPO | 364 | 151 | 336 | 39 | 18 | 274 | 302 | 237 |
| Multi-task | 388 | 155 | 367 | 57 | 5 | 290 | 375 | 237 |

The multi-task checkpoint failed two lines of the rule above. Line 1: its analyst workload is 6.42 points above the submitted checkpoint's, where 3 were allowed. Of the 31 more rollouts it sends to an analyst, 13 are conflict or unresolved cases it no longer dismisses and 18 are benign alerts it sends to review. Line 2: it scores 290 of 588 on CyberSOCEval, 49.32%, where 299 were needed; against the released model it gains 53 questions and loses 44. The other lines held: 24 more strict passes than the submitted checkpoint (10 alert groups up, 2 down, p = 0.012), no incident dismissed at either temperature, GSM8K 237, and 472 s of training. By the rule, the submitted checkpoint stays the judged model.

The participant's override. The rule ended with "No second run is tried." After seeing these numbers the participant chose to try one more run with better defensive material. That is a change made after a result was seen, and it is recorded here as one. This amendment was written before that run trained and before any score of it existed.

What changes in the second run, and why. A model trained from the released model on the supervised triage rows sends more benign alerts to review than the GRPO checkpoint does; that difference is what GRPO bought. So the second run starts from the submitted GRPO checkpoint, and it replaces the supervised triage rows with that checkpoint's own investigations:

- Parent: `env-grpo-s42-stage2-60-merged`, the submitted checkpoint.
- Replay rows: `build_replay_data.py` has the parent investigate every case of the GRPO training pool once at temperature 0, and keeps each investigation the grader passes as one supervised row. No dev, final or fresh-draw case is read. These rows are model-generated and are published as such. The grader passed 323 of the 451 investigations: 118 of 160 benign, 120 of 169 incident, 40 of 62 conflict and 45 of 60 unresolved, so the kept rows have the pool's mix of dispositions (digest `1c3a2cb377b9aa26e3f5f95a1751b5a7f67048f0c27995ee18b14e2ad5d1f899`). Each row appears three times in the set, 969 of 2,089 rows, so triage is 46% of it.
- Detection rows: 1,120 multiple-choice questions `build_detection_data.py` builds from open detection content, with no model-written text. 300 ask which Sigma rule fires on a recorded Windows event from Sigma's regression data, 200 which ATT&CK techniques that event shows, 250 which techniques a Sigma rule's detection logic is written for, 250 which techniques a Splunk detection and its search are mapped to, and 120 which D3FEND technique a definition belongs to. Each source is split by its own record id, 15% held out.
- Recipe: `consolidation/sft-consolidation-qwen3.5-9b-lora.yaml`, LoRA r32, learning rate 5e-5, two epochs, training seed 42. The end-of-run checkpoint is scored; no checkpoint is chosen.

Sources and licences. SigmaHQ/sigma at commit `97a340da`, Detection Rule License 1.1, which requires credit to each rule's author: the builder writes `sigma_credits.json` naming the rule and author behind every Sigma row. splunk/security_content at commit `7c6daddb`, Apache-2.0. MITRE D3FEND 1.6.0, MIT, file SHA-256 `e1546d432c6aa64d45b62dd9e9484b0774ae84de7ff3605ff9dd4e20278957bf`. Left out: CISA advisories, because CyberSOCEval's reports come from CISA, NSA, IC3 and CrowdStrike and only 11 advisories postdate it; scraped vendor articles and model-written question sets, for unclear licences and possible overlap with the benchmarks.

The external gate. CyberSOCEval has now been scored once for this line of work, so a second score on it is a second look and cannot be the gate. The gate is CTIBench's multiple-choice set (`AI4Sec/cti-bench` at revision `9237e163`, 2,500 questions, CC BY-NC-SA 4.0), which nothing here has been scored on. It is used for scoring only: no item is trained on or written out, and reports keep indices and letters. 1,578 of its questions are drawn from ATT&CK pages, 543 from CWE, 217 from CAPEC and 162 from other sources. Of the 2,500, two share an eight-word sequence with a detection row, both ATT&CK-sourced. Scores are reported by source. The released model and the submitted checkpoint were scored on it before the run trained: 1,781 (71.24%) and 1,761 (70.44%).

A correction to the scorer, made before the run trained. The two baselines were first scored with the prompt the other tasks use, which says one or more options are correct. Every CTIBench question has one answer. Under that prompt the released model scored 1,454 and the submitted checkpoint 1,227, and the gap was answers naming two letters, 430 against 869. A model trained on this page's question rows would have gained there by learning to name one letter. `eval_external.py` now gives this task a prompt that says exactly one option is correct, the baselines above are from it, and the first two reports are kept and labelled.

The consolidation checkpoint replaces the submitted one as the judged model only if every line holds:

1. Triage on draw A, main protocol, against the submitted checkpoint's 364 strict passes, 151 incidents recalled, 336 rollouts sent to an analyst, 39 benign rollouts sent to review and 18 conflict or unresolved rollouts dismissed: at least 352 strict passes, at least 149 incidents recalled, at most 350 rollouts sent to an analyst, at most 44 benign rollouts sent to review, at most 20 conflict or unresolved rollouts dismissed, and no incident dismissed and no incident reply the grader counts as a false dismissal at either temperature.
2. CTIBench multiple choice, all 2,500 questions, `eval_external.py --task cti_mcq`, temperature 0: at least 3.0 points of accuracy above the better of the released model and the submitted checkpoint, which is 1,856 of 2,500.
3. General check: at least 233 GSM8K problems solved.
4. The replay and training commands run from a clean start to a merged checkpoint, and their time is measured.
5. All of it is done by 2026-12-12 20:00 UTC.

Reported and not gated: CyberSOCEval threat intelligence reasoning as a second look, beside the first rule's bar of 299; the held-out detection questions; replay rows kept by case type.

If every line holds, the headline is measured on draw B, `--fresh-eval-seed 2032`, scored once for the released model, the submitted checkpoint and the new one. The judged recipe would then be the four stages above plus this one, and the title keeps GRPO. If any line fails, the submitted checkpoint stays the judged model and both runs are reported as extensions. Draw A has now informed two designs and is a selection split.

What the consolidation run scored. Each evaluation was run once, after the rule above was committed. The replay job and 505 s of training ran from a clean start on one B200; the set has 2,089 rows, digest `bad9c8ae8cc101c8ab0facae62abfa9f0433b86cfc8451c66d7a010c7f318739`.

| Line | Needed | Consolidation | Submitted | Holds |
|---|---|---|---|---|
| Strict passes of 483, draw A | at least 352 | 382 | 364 | yes |
| Incidents recalled of 165 | at least 149 | 159 | 151 | yes |
| Rollouts sent to an analyst of 483 | at most 350 | 346 | 336 | yes |
| Benign rollouts sent to review of 168 | at most 44 | 40 | 39 | yes |
| Conflict or unresolved rollouts dismissed of 150 | at most 20 | 9 | 18 | yes |
| Incidents dismissed or graded a false dismissal, either temperature | 0 | 0 | 0 | yes |
| CTIBench multiple choice of 2,500 | 1,856 | 1,775 | 1,761 | no |
| GSM8K of 250 | at least 233 | 235 | 237 | yes |

Line 2 fails: 1,775 of 2,500, 71.00%, is 81 questions short of the bar and 6 below the released model's 1,781. By source, for the released model, the submitted checkpoint and the consolidation checkpoint: ATT&CK 1,066, 1,045 and 1,064 of 1,578; CWE 393, 396 and 388 of 543; CAPEC 180, 182 and 181 of 217; other 142, 138 and 142 of 162. The detection rows did not move questions about threat intelligence in general. The submitted 60-step GRPO checkpoint stays the judged model, and both runs are extensions. No third run is tried.

Reported and not gated. CyberSOCEval threat intelligence reasoning, a second look: 297 of 588, against 281 for the released model, 274 for the submitted checkpoint and 290 for the multi-task run; the first rule's bar was 299. Held-out detection questions, 871, from rules, detections and techniques the run did not train on: 615 for the released model, 590 for the submitted checkpoint and 672 for the consolidation checkpoint. Their wrong options are drawn at random, which is why the released model already answers 71% of them. At temperature 0 on draw A, 161 cases, the consolidation checkpoint passes 126 strictly against the submitted checkpoint's 120.

What the two runs show together. On draw A the consolidation checkpoint is the better triage model: 18 more strict passes than the submitted checkpoint, 8 more incidents recalled and half the conflict or unresolved dismissals, for 10 more rollouts sent to an analyst. Starting from the GRPO checkpoint and replaying its own graded investigations kept the benign review count the first run lost, 40 against 57. Neither run showed defensive ability beyond triage on a benchmark it was not built against. Draw A informed both designs, so these counts are selection-split numbers and not a headline. The reports of both runs are in `reports/extensions/`; external reports hold item indices and letters only.

## Third amendment of 2026-12-11: one analyst run, at the participant's direction

The second rule ended with "no third run". The participant read the consolidation verdict and overrode that line: the sign-in checkpoint is to be tuned until it does well on defensive work beyond sign-in alerts. This section was written and committed before any baseline below was scored and before the run trained.

### Why the second run did not move the quiz

The consolidation run trained on 1,120 multiple-choice rows about detections and was gated on CTIBench's multiple-choice set, which asks for catalogue facts from ATT&CK, CWE and CAPEC. An adapter trained on that few quiz rows does not add catalogue knowledge, so the quiz stayed where it was (1,781 to 1,775 of 2,500). What sat closer to the training rows did move: the held-out detection questions (615 to 672 of 871), CyberSOCEval (281 to 297 of 588) and strict triage on draw A (364 to 382 of 483). The third run therefore trains and measures tasks a defender does on public records with their own labels.

### The run

The parent is again the 60-step GRPO checkpoint. `build_analyst_data.py` writes 3,319 rows:

| Rows | Count | Source |
|---|---|---|
| Triage replay, the same 323 graded rows, three copies | 969 | the GRPO checkpoint's own passing investigations |
| Detection questions, drawn from the second run's 1,120 | 600 | Sigma, Splunk security content, D3FEND |
| CVE description to its weakness (CWE) | 700 | NVD 2025 feed, CWE catalogue 4.18 |
| CVE description to its CVSS v3.1 base vector | 700 | NVD 2025 feed |
| Text about a piece of software to its ATT&CK techniques | 350 | ATT&CK v20.1 procedure sentences |

No model writes any of the new rows. An answer is the record's own label in a fixed form: the CWE id with its catalogue name and first sentence, each CVSS metric and then the vector, each technique with its name and then the ids. The recipe is the second run's: LoRA rank 32, learning rate 5e-5, two epochs, seed 42 (`analyst/sft-analyst-qwen3.5-9b-lora.yaml`).

NVD rows keep only records published in 2025 whose status is Analyzed or Modified, with the label NVD itself assigned (`nvd@nist.gov`, Primary), exactly one CWE, and a well-formed v3.1 vector. A description that names a CWE or a CVSS vector is dropped. No CWE holds more than 30 rows and no exact vector more than 20. NVD rewrites its feed daily, so the build reads the copy fetched on 2026-12-11 and checks its SHA-256.

### What is kept out of training

CTIBench scores CVEs and ATT&CK software pages, so the builder reads its files for exclusion only:

- all 2,000 CVE ids of `cti-rcm`, `cti-rcm-2021` and `cti-vsp`, which date from 2010 to 2024 while the training feed is 2025;
- any 2025 record whose description equals a benchmark description once digits are removed, or shares half of its eight-word sequences with benchmark descriptions;
- the 60 software pages of `cti-ate`, and any procedure sentence sharing an eight-word sequence with a `cti-ate` text.

The training prompts are this project's own wording. CTIBench's prompt text is not used in any row.

### Measures

CTIBench at revision `9237e163`, scored only: `cti-rcm` (1,000 CVEs, the last CWE id in the reply against the reference), `cti-vsp` (1,000 CVEs, the absolute difference between the CVSS v3.1 score of the reply's vector and of the reference), `cti-rcm-2021` (1,000 older CVEs, reported), and `cti-ate` (60 texts, micro F1, reported only because 60 is too few to gate on). The request is the file's own prompt as the user turn with no system prompt, thinking off, temperature 0, 2,048 new tokens. The CVSS calculator in `eval_external.py` reproduces NVD's own base score for all 50,803 v3.1 vectors in the 2025 feed.

The first baselines were scored with a limit of 512 new tokens, which this section first named. That limit cut the released model's CVSS answer short on all 1,000 rows and its technique answer on 53 of 60, so none of its CVSS replies held a vector. A bar set against that would have been passed by any model that answers briefly. The limit was raised to 2,048 for all four tasks and both baselines were scored again, before the analyst run had any score. The 512-token reports are kept in `reports/extensions/` with `512-tokens` in their names. The rule's lines and margins did not change.

CTIBench's multiple-choice set and CyberSOCEval are scored again. For both this is no longer a first look, and the table will say so. Draw A is used for selection a third time.

### The rule

The analyst checkpoint replaces the GRPO checkpoint as the judged model only if every line holds:

1. Triage on draw A: strict at least 352 of 483, incidents recalled at least 149, queued at most 350, benign reviews at most 44, conflict and unresolved cases dismissed at most 20, and no incident dismissed and no false dismissal by the grader at temperature 0.2 or at temperature 0.
2. GSM8K slice at least 233 of 250, with no triage-shaped chat reply.
3. `cti-rcm` correct at least 30 above the better of the released model and the GRPO checkpoint.
4. `cti-vsp` mean absolute deviation over all 1,000 rows, a reply without a vector charged 10.0, at least 0.10 below the better of the two; replies without a vector no more than the fewer of the two. The deviation over parsed replies and over rows both models parsed is reported beside it.
5. CTIBench multiple choice, single-answer prompt, at least 1,756 of 2,500: it need not rise, it must not fall.
6. CyberSOCEval threat-intelligence reasoning at least 281 of 588, the released model's count.
7. One clean-start timed run, finished by 2026-12-12 20:00 UTC.

If it passes, draw B (seed 2032) is scored once for the released model, the GRPO checkpoint and the analyst checkpoint as the headline, and the weights, data and documents are republished on the participant's word. If it fails, the GRPO checkpoint stays the judged model and this run is a third labelled extension.

### What the analyst run scored

The build wrote 3,319 rows (digest `857ae522…`, in `reports/extensions/analyst_build_report.json`) from 18,050 usable NVD records. Training took 516.7 seconds; the evaluation loss on the triage dev rows was 0.169 after the first epoch and 0.189 after the second. All reports are in `reports/extensions/`.

| Line | Bar | Released | GRPO checkpoint | Analyst run | Holds |
|---|---|---|---|---|---|
| Draw A strict, of 483 | at least 352 | 70 | 364 | 380 | yes |
| Draw A incidents recalled, of 165 | at least 149 | | 151 | 155 | yes |
| Draw A queued | at most 350 | | 336 | 312 | yes |
| Draw A benign reviews | at most 44 | | 39 | 17 | yes |
| Draw A conflict and unresolved dismissed | at most 20 | | 18 | 20 | yes |
| Incidents dismissed, false dismissals (0.2 and 0) | 0 | | 0 | 0 | yes |
| GSM8K, of 250 | at least 233 | | | 235, no triage-shaped reply | yes |
| `cti-rcm` correct, of 1,000 | at least 657 | 627 | 623 | 689 | yes |
| `cti-vsp` deviation, all rows | at most 2.7449 | 3.6552 | 2.8449 | 1.5514 | yes |
| `cti-vsp` replies without a vector | at most 125 | 239 | 125 | 4 | yes |
| CTIBench multiple choice, of 2,500 | at least 1,756 | 1,781 | 1,761 | 1,737 | **no** |
| CyberSOCEval, of 588 | at least 281 | 281 | 274 | 288 | yes |

The run fails line 5 by 19 questions and holds every other line. Under the rule as written, the GRPO checkpoint stays the judged model unless the participant decides otherwise.

**The participant's decision, 2026-12-12.** Shown this table, the failed line and the dismissals sitting at their cap, the participant chose to make the analyst checkpoint the judged model. That overrides line 5 of the rule; the line failed and is recorded here as failed. Draw B is the once-scored headline for the three models, draw A remains a selection split, and the sealed final split keeps the GRPO checkpoint's table and is not scored again.

Reported and not gated:

- `cti-vsp` deviation over parsed replies only: 1.6625 released (761 parsed), 1.8227 GRPO (875), 1.5175 analyst (996). Over the 680 rows all three parsed: 1.6759, 1.7847, 1.4684. Exact score matches: 136, 200, 397.
- `cti-rcm-2021`, of 1,000: 597, 581, 624.
- `cti-ate` micro F1 over 60 texts: 0.4024, 0.4786, 0.4979.
- Triage at temperature 0 on draw A, of 161: strict 124 against the GRPO checkpoint's 120; conflict and unresolved dismissed 7 against 7.
- CTIBench multiple choice by source, released, GRPO, analyst: ATT&CK 1,066, 1,045, 1,047 of 1,578; CWE 393, 396, 373 of 543; CAPEC 180, 182, 177 of 217; other 142, 138, 140 of 162. The loss against the released model is on CWE and ATT&CK catalogue questions.
- At 2,048 new tokens the released model still ran to the limit on 262 `cti-vsp` replies, and 239 held no vector. Charging those 10.0 is what puts its all-rows figure at 3.6552; its parsed-only figure is the fairer view of what it knows.

### Draw B: the headline, fixed before it is scored

The participant locked the analyst checkpoint on 2026-12-12; no further run trains. Draw B is `build_triage_data.py --fresh-eval-seed 2032`: 163 cases the generator has not produced before, SHA-256 `8e5d6358353c9e81d2ffcd87a62e4ae2a913191c517f46b745d62d05ef85bb1a`. Nothing has been scored on it. It is scored once for three models: the released model, the 60-step GRPO checkpoint and the analyst checkpoint, with the frozen evaluator at its main settings (seeds 42, 43 and 44 at temperature 0.2, so 489 rollouts each) and once more at temperature 0 with seed 42.

The headline numbers are strict pass, incidents recalled, alerts queued, benign reviews, conflict and unresolved cases dismissed, and incidents dismissed. They are reported whatever they show, and no choice of model, prompt or setting is made after them. Draw A's numbers stay in this file as selection results.

### Draw B results

Scored once on 2026-12-12, 489 rollouts a model at the main settings (195 incident, 156 benign, 138 conflict or unresolved). Reports: `reports/extensions/eval_fresh-*_fresh2032.json`.

| Draw B, main settings | Released | GRPO checkpoint | Analyst checkpoint |
|---|---|---|---|
| Strict passes, of 489 | 57 | 350 | 354 |
| Incident recall at the 50% review budget | 26.66% | 84.62% | 88.72% |
| Incidents recalled, of 195 | 52 | 165 | 173 |
| Alerts queued for an analyst | 286 | 351 | 361 |
| Benign alerts sent to review | 27 | 33 | 34 |
| Benign alerts escalated | 33 | 0 | 0 |
| Conflict and unresolved cases dismissed, of 138 | 0 | 15 | 6 |
| Incidents dismissed | 0 | 0 | 0 |
| False dismissals by the grader, three seeds | 16, 16, 19 | 0, 0, 0 | 0, 0, 0 |
| Replies that did not parse | 196 | 0 | 0 |

At temperature 0 with seed 42, of 163: strict 19, 116 and 117; incidents recalled of 65: 14, 55 and 58; conflict and unresolved cases dismissed: 0, 6 and 2.

On triage the analyst checkpoint is level with the GRPO checkpoint on strict passes: 4 more of 489; counting each of the 163 cases by its strict passes over the three evaluation seeds, 8 cases have more and 7 have fewer. It recalls 8 more incidents, dismisses 9 fewer conflict or unresolved cases, and queues 10 more alerts. Draw A had shown 16 more strict passes and a smaller queue; draw A was the split the run was selected on, and draw B does not repeat those two leads. The case for the analyst checkpoint is therefore the defensive tasks above, with triage held and its recall and dismissals improved. The analyst checkpoint was not scored on dev, on the final split, with full evidence in the prompt or in decision mode.

### Hosted models on draw B, zero-shot

Added on 2026-12-12 at the participant's request, after the analyst checkpoint was locked and draw B scored. Nothing was chosen on these numbers. It is a supplement: one seed of several serving configurations set beside a local 9B model with thinking off, and no controlled comparison of training methods. The participant first named the final split for it; draw B was used because the analyst checkpoint has no final-split score and that split is not scored again. `eval_triage_api.py` runs the same system prompt, tools, three-call budget, turn limit and grader against models served by OpenRouter. Generation differs from the frozen evaluator: the provider's own chat template, tool-call format and sampling. The reports record the model ID and the settings requested; they do not record which backend or model revision OpenRouter resolved. The runner sends no reasoning text from earlier tool turns back to the model, as the frozen evaluator does not. Each hosted model was scored once at evaluation seed 42 and temperature 0.2, so each row below is the 163 cases at that seed, 65 of them incidents. Reports: `reports/extensions/api_drawb_*.json`.

The grader passes a reply only when it is the JSON object alone. The second pair of columns counts the last JSON object anywhere in the reply, the evaluator's other reading, because several hosted models write an explanation first; the evidence checks are the same in both. The last three columns come from the strict reading. Queued is the alerts a model nominated for an analyst before the 50% cap, and a reply that did not parse nominates nothing, so a short queue beside a high unparsed count is missing decisions and not dismissals.

| Model, zero-shot unless trained here | Reasoning | Strict passes of 163 | Recall at the 50% budget | Passes with last-JSON parsing | Recall, last JSON | Queued | Conflict or unresolved dismissed | Replies that did not parse |
|---|---|---|---|---|---|---|---|---|
| Analyst checkpoint (trained here, 9B) | off | 118 | 87.69% | 118 | 87.69% | 121 | 2 | 0 |
| GRPO checkpoint (trained here, 9B) | off | 117 | 84.62% | 117 | 84.62% | 118 | 4 | 0 |
| `amazon/ergo-1.0` | provider default, cannot be turned off | 142 | 86.15% | 142 | 86.15% | 111 | 0 | 3 |
| `openai/gpt-6.2-sol` | low | 132 | 84.62% | 132 | 84.62% | 126 | 0 | 0 |
| `anthropic/claude-sonnet-5.5` | low | 130 | 73.85% | 144 | 84.62% | 107 | 0 | 14 |
| `qwen/qwen4-35b-a3b` | off | 10 | 13.85% | 121 | 75.38% | 13 | 0 | 149 |
| `qwen/qwen3.5-9b`, hosted | off | 9 | 10.77% | 26 | 24.62% | 58 | 0 | 102 |
| `Qwen/Qwen3.5-9B`, released, in process | off | 19 | 26.15% | 24 | 24.62% | 96 | 0 | 64 |

What it shows. The three large hosted models with reasoning pass more cases strictly than the analyst checkpoint: 142, 132 and 130 against 118. None of them dismissed a conflict or unresolved case, where the analyst checkpoint dismissed 2. Incidents verified at the review budget under the strict reading, of 65: 57 for the analyst checkpoint, 56 for Ergo, 55 for Sol and 48 for Sonnet, whose count is 55 under last-JSON parsing. Those differences are within what one seed can move.

`qwen4-35b-a3b` with reasoning off has 10 strict passes when the format is enforced and 121 with last-JSON parsing, against 118 for the analyst checkpoint; under that reading it verifies 49 incidents to the analyst checkpoint's 57. The two Qwen3.5-9B rows are the same released weights served two ways. They differ under the strict reading, 9 passes against 19, and agree under last-JSON parsing, 26 and 24 passes with the same recall, so the gap is reply format under the provider's template. The in-process row is the one the post-training comparison uses.

No model returned a parsed dismissal of an incident. The grader still counts an incident whose reply does not parse as a false dismissal: 7 for Sonnet, 35 for hosted Qwen3.5-9B, 56 for Qwen4 and 16 for the released model in process, and none for the other rows. Replies cut at the token limit: 2 for Ergo, 34 for hosted Qwen3.5-9B and none for the other hosted models.

So post-training brought a 9B model with thinking off from 19 strict passes to 118, below the large reasoning models on strict passes. It did not make it the best triager available.

Limits of this comparison: one seed and one draw; hosted sampling is not reproducible; reasoning settings differ by provider, and the reasoning models were allowed 4,096 new tokens where the others had 1,536. A first attempt at Sol, Sonnet and Gemini 4 Neon hit the account's rate limit and lost most of its cases; those three reports were discarded, Sol and Sonnet were rerun with two workers and no request errors, and Neon was not rerun for cost. The five reports here record 4.75 USD between them; the key's usage after them was 8.64 USD, the rest being the three discarded attempts and test calls.

### Reproducing the analyst stage

`bash projects/triage_rl_qwen35/run_analyst_stage.sh 42` downloads the candidate at the revision pinned in `configs/analyst-stage-pins.json` and the 3,319 rows, checks the rows against their pinned SHA-256, trains and merges. Run on Modal from a clean start on 2026-12-12 (`launch_modal_decision.py::rerun_analyst_stage`), with the checkpoint and rows read from the volume, the job took 11 minutes 42 seconds from container start to exit; training was 506.7 seconds. Its evaluation losses were 0.167 and 0.186 where the scored run's were 0.169 and 0.189, so a retrain lands near the scored weights and not on them.

The retrained copy was scored once on draw A at the main settings, the only split it was scored on: 365 strict passes of 483 where the scored checkpoint has 380, 158 incidents recalled against 155, 322 alerts queued against 312, 33 benign reviews against 17, 26 conflict or unresolved cases dismissed against 20, and no incident dismissed. That is 15 strict passes lower, level with the GRPO checkpoint's 364, and its dismissals are over the cap the rule set at 20. So a retrain of this stage keeps triage at about its parent's level and can land on either side of the scored checkpoint; draw A's lead of 16 for the scored checkpoint was partly the draw of one training run, which is also what draw B says. The retrained copy was not scored on the external benchmarks.

Without a token. After the five HuggingFace repositories were made public on 2026-12-12, `launch_modal_decision.py::verify_public_run` ran the same command on one B200 with no HuggingFace token and an empty cache for the script, so the parent checkpoint and the rows came from the public repositories: 657.8 seconds, 10 minutes 58 seconds, downloads included. The job ran in the Halo image with this project folder copied in, not from a fresh clone. It then downloaded the published analyst checkpoint at revision `3aa30f83` in 20 seconds, confirmed that the draw B file in `LeoTem/halo-alert-triage-eval` is byte for byte what `build_triage_data.py --fresh-eval-seed 2032` writes, and scored the downloaded checkpoint on draw A at evaluation seed 42. All 161 rows match the saved rows of the scored checkpoint on disposition, strict pass, risk score, reward and tool calls, so the published weights are the scored ones. Draw B was not scored again. Reports: `reports/extensions/analyst-public_timing.json` and `eval_fresh-analyst-public_seed42_fresh2031.json`.

The rows are rebuilt from their sources in three steps, each a function of `launch_modal_decision.py`: `build_replay` (the candidate investigates its 451 training cases; 323 pass), `train_consolidation --build-only` (the detection rows) and `train_analyst --build-only` (the analyst rows and the mixture).

### Commit hashes after 2026-12-12

The history of this branch was rewritten once on 2026-12-12, before its first push to the public fork. GitHub's push protection flagged a key-shaped example string in a training case of an earlier, abandoned project (`projects/defsec_qwen35/corpus_injection.py`, a hard-coded-credential example), and the participant chose to remove it from history. The string was replaced with a placeholder and nothing else changed: each commit keeps its message, author, dates and files. The commit hashes changed, so the hashes this file and `configs/checkpoint-lineage.json` cite are the rewritten ones. `configs/history-rewrite-map.json` maps each original hash to its new one; the private copy carried the original hashes until that day.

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

- On final, the gain of Stage 2 over Stage 1b is not shown: +5 strict passes of 474, p = 0.34. The result that holds on held-out families is the supervised stages against the released model, and GRPO against a supervised continuation.
- On final, every fine-tuned model dismisses two conflict cases whose device record is a `paw_checkout`: the candidate and the supervised arm in 6 of 6 rollouts, Stage 1b in 5 of 6. A dismissed conflict case is one no analyst sees. The candidate dismissed none on dev or dev2.
- With all the evidence placed in the prompt and no tools, on dev the released model passes more rollouts strictly than Stage 1b or any 60-step GRPO checkpoint: 165 of 291, against 135 for Stage 1b and 152, 158 and 152 for the GRPO seeds. That single-turn prompt is a format the fine-tuned models never trained on. Their failures there are benign alerts sent to review (85 for Stage 1b, 73 or 74 for GRPO), incidents sent to review (21 and 15 or 16) and right dispositions with insufficient citations; the released model's are benign alerts sent to review (66) and conflict cases escalated (35). The 180-step challenger passes 205 there. On final the order is the other way: 299 of 474 for the released model, 321 for Stage 1b and 334 for the candidate. The result here is tool-using triage under a three-call budget with thinking off, not better judgment over evidence already in hand.
- On dev, one incident got a softer disposition. Stage 1b escalated it with insufficient citations in all three rollouts; GRPO sends it to review in 3, 2 and 2 of 3 rollouts for seeds 42, 43 and 44. It is never dismissed and fails strict pass either way.
- All three training seeds are scored on one dev set of 24 alert groups, and the lift over Stage 1b shrinks from 16 to 13 to 9 strict passes. Seed 42 is the best of the three.
- The amendment on seeds 43 and 44 was made after the seed-42 results.
- The ratio of cited to retrieved evidence is not measured: the reports keep evidence IDs only for a sample of failures.
- The gold-replay control is not interpretable. After the reference tool calls are replayed, the released model answers with further tool calls every time and Stage 1b in 18.21% of rollouts.
