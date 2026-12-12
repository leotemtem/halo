# From sign-in alert triage to a defensive analyst: post-training Qwen3.5-9B with Halo

Writeup for the White Circle Halo Competition, track `ft-hf`, best-use track `modal`.

Team lead: @leotemtem

## What we did and why

A security analyst who gets a sign-in alert looks up a few records, decides whether the account is compromised, and writes down which records decided it. Most alerts are benign, and the ones that are not have to reach a person. We post-trained `Qwen/Qwen3.5-9B` with Halo to do the first pass of that job.

The model gets one cloud sign-in alert and five read-only tools: sign-in history, the device record, approved changes, IP reputation and MFA events. It may make three calls. Then it answers `escalate`, `dismiss` or `request_analyst_review`, with a risk score and the IDs of the records it relies on. A deterministic grader passes a reply only when the disposition is right and the cited records are enough to decide the case. The model reads telemetry and recommends. It takes no action.

We wanted to know three things. Can a 9B model learn this from a few hundred examples? Does multi-turn reinforcement learning on Halo's environment trainer add anything over supervised training on the same alerts? And can a model that is good at this one job be widened to other defensive work without losing it?

The submitted model is the answer to the third question: the triage checkpoint with one more supervised stage on vulnerability, detection and ATT&CK tasks. We call it the analyst checkpoint. The first two questions were answered by the triage checkpoint it grew from, and that part of the story comes first.

## The data

The data is synthetic and generated in code; no model wrote any of it. Each label follows from the records: a runbook reads every tool response as a compromise indicator, a legitimising record, an unresolved record or neutral, and two independent readings decide the alert. Cases come in groups that share one visible alert over different records, so the alert text alone never gives the answer. Some cases carry an untrusted note that argues for escalation or dismissal, paired with a twin that has a neutral note.

Train, dev and final decide their cases with disjoint mechanisms: 399, 97 and 158 cases. The final split was sealed. We scored it once, after freezing the code, with no threshold and nothing chosen on it.

## Method: the triage checkpoint

The triage checkpoint has three stages, all LoRA adapters trained with Halo.

1. **Stage 1.** SFT on 399 verified investigations, 3 epochs.
2. **Stage 1b.** A second SFT on 609 reference and recovery investigations, 2 epochs. Recovery rows show what to do after a lookup that did not settle the case.
3. **Stage 2.** 60 steps of multi-turn GRPO from Stage 1b on Halo's environment trainer, against a vLLM rollout server that receives the trainer's weights after each step. One alert a step, 8 rollouts an alert, rollout temperature 0.8, learning rate 1e-5 on a cosine schedule. The reward is the grader. A lookup earns nothing for being made.

Before any Stage 2 run we wrote down the rules: which saves are eligible, the paired test against Stage 1b that respects alert groups, and its threshold. We also trained a control, a supervised continuation from Stage 1b on the same 60 alerts in the same order, so that GRPO is compared with supervised training at matched exposure.

The metric fixed at the start is verified incident recall at a 50% review budget: the share of real incidents that the model escalates with sufficient evidence, when an analyst can look at half of the alerts. Strict passes, the count of fully correct replies, are reported beside it.

## Results: the triage checkpoint

On dev, GRPO step 60 passed 257 of 291 rollouts strictly against Stage 1b's 241, the only save under the pre-set threshold (p = 0.0078). Two more training seeds gave +13 and +9. That made it the triage checkpoint, `LeoTem/qwen3.5-9b-alert-triage-grpo`.

The sealed final split, 158 cases at three evaluation seeds, 474 rollouts of which 171 are incidents:

| Model | Incidents recalled at a 50% review budget, of 171 | Strict passes of 474 | Sent to an analyst, of 474 | Conflict or unresolved cases dismissed, of 150 |
|---|---|---|---|---|
| `Qwen/Qwen3.5-9B`, released | 41 (23.98%) | 50 | 255 | 0 |
| Stage 1b, supervised | 163 (95.32%) | 358 | 345 | 5 |
| GRPO checkpoint, Stage 1b plus GRPO | 163 (95.32%) | 363 | 336 | 6 |
| Supervised continuation on the same alerts | 164 (95.91%) | 348 | 335 | 6 |

Three things to read from it.

**Post-training works.** Recall goes from 23.98% to 95.32%. The released model's trouble is the format and the budget: 44.51% of its replies did not parse and 19.62% ran to the token cap. No model answered `dismiss` on an incident.

**Reinforcement learning did not add to its supervised parent.** Stage 1b recalls the same 163 incidents, at every seed. The dev gain on strict passes, +16 of 291, did not replicate on final: +5 of 474, with a 95% group bootstrap interval of -3 to 13 and an exact paired p of 0.34. So the answer to our second question is no, on this evidence.

**GRPO was the safer way to keep training.** The supervised continuation fell 10 strict passes below Stage 1b, and GRPO leads it by 15 (p = 0.025), as it led by 21 on dev. On recall the supervised arm is one incident rollout ahead.

There is one failure we did not see before final. Every fine-tuned model dismisses the same two conflict cases, which the reference sends to an analyst: the GRPO checkpoint in 6 of 6 rollouts and Stage 1b in 5 of 6. In both, the legitimising record is a `paw_checkout` device record, a rule that only the final split uses, set against a compromise indicator from another source. Dev and a second validation set showed no such dismissal for the checkpoint.

Other checks on final: at temperature 0 the three models pass 21, 118 and 121 of 158. With all the evidence placed in the prompt and no tools they pass 299, 321 and 334 of 474. On 250 GSM8K test problems they solve 232, 235 and 237, so general ability was not damaged.

We also tried a longer run. Under a rule written before it ran, a 180-step GRPO run scored +16 strict passes of 924 over the checkpoint on a second validation set of 308 new cases, p = 0.094 where the rule asked for 0.05. We kept the 60-step checkpoint and report the run as no demonstrated gain.

## The analyst stage

A model that only triages sign-in alerts is a narrow thing. After the final split was scored we tried to widen it, under one constraint: each attempt had a pass rule written and committed before it trained, and the sealed final split was never touched again.

**Two attempts that failed their rules.** The first retrained from the released model on triage rows plus multiple-choice questions built from ATT&CK. It sent too many alerts to review and missed its bar on CyberSOCEval. The second started from the GRPO checkpoint and added questions built from Sigma rules, Splunk detections and D3FEND. It kept triage but did not move CTIBench's knowledge quiz, which was its gate. The lesson from both: a LoRA adapter trained on a thousand quiz rows does not add catalogue knowledge. What moved was whatever sat close to the training rows.

**The third attempt trains tasks, not quizzes.** `build_analyst_data.py` writes 3,319 rows from public records with their own labels:

| Rows | Count | Source |
|---|---|---|
| Triage replay: the GRPO checkpoint's own investigations that the grader passes, three copies | 969 | 323 of its 451 training cases |
| Detection questions | 600 | Sigma, Splunk security content, D3FEND |
| CVE description to its weakness (CWE) | 700 | NVD 2025 feed, CWE catalogue |
| CVE description to its CVSS v3.1 vector | 700 | NVD 2025 feed |
| Text about a piece of software to its ATT&CK techniques | 350 | ATT&CK procedure sentences |

The replay rows are the only ones a model wrote, and it is our own checkpoint, filtered by the grader. They are there so the new stage does not forget triage. Every other answer is the record's own label in a fixed form. The stage is two epochs of LoRA SFT from the GRPO checkpoint and takes nine minutes on one B200.

We measured on CTIBench and CyberSOCEval, which are scored and never trained on. CTIBench scores CVEs from 2010 to 2024; the training CVEs are from 2025, and every CVE, description and software page the benchmark uses is excluded by ID and by text overlap.

**What it scored.** Released model, GRPO checkpoint, analyst checkpoint:

| Measure | Released | GRPO | Analyst |
|---|---|---|---|
| CTIBench CVE to CWE, correct of 1,000 | 627 | 623 | 689 |
| CTIBench CVE to CWE, older CVEs, of 1,000 | 597 | 581 | 624 |
| CTIBench CVSS v3.1, exact score of 1,000 | 136 | 200 | 397 |
| CTIBench CVSS, deviation on the 680 rows all three answered | 1.68 | 1.78 | 1.47 |
| CTIBench CVSS, replies with no vector, of 1,000 | 239 | 125 | 4 |
| CTIBench technique extraction, F1 on 60 texts | 0.40 | 0.48 | 0.50 |
| CyberSOCEval threat-intelligence reasoning, of 588 | 281 | 274 | 288 |
| CTIBench multiple-choice quiz, of 2,500 | 1,781 | 1,761 | 1,737 |
| GSM8K, of 250 | 232 | 237 | 235 |

The pass rule had seven lines. Six held. The quiz line did not: the floor was 1,756 and the run scored 1,737, about one point under the GRPO checkpoint. By the rule the GRPO checkpoint should have stayed. The participant looked at the table and decided the trade was worth it, and we say so here instead of rewriting the rule.

**Triage on a clean draw.** The runs were selected on one fresh draw of cases, draw A, so we scored a second, draw B, once, after the checkpoint was locked and after writing down how it would be used:

| Draw B, 163 cases, 489 rollouts | Released | GRPO | Analyst |
|---|---|---|---|
| Incident recall at a 50% review budget | 26.66% | 84.62% | 88.72% |
| Strict passes | 57 | 350 | 354 |
| Alerts sent to an analyst | 286 | 351 | 361 |
| Conflict or unresolved cases dismissed, of 138 | 0 | 15 | 6 |
| Incidents dismissed, of 195 | 0 | 0 | 0 |

On triage the analyst checkpoint is level with the GRPO checkpoint. Draw A had shown it 16 strict passes ahead with a smaller queue; draw B shows 4 ahead, 8 cases better and 7 worse, with a slightly larger queue. It recalls 8 more incidents and dismisses 9 fewer ambiguous cases. The analyst stage added defensive skills and kept triage. It did not improve triage.

**Against hosted models.** After locking the checkpoint we ran the same task, zero-shot, on models served by OpenRouter: one evaluation seed, the same 163 cases, tools, budget and grader. Of 163 cases the analyst checkpoint passes 118 strictly. `amazon/ergo-1.0` passes 142, `openai/gpt-6.2-sol` 132 and `anthropic/claude-sonnet-5.5` 130, all with reasoning on. `qwen/qwen4-35b-a3b` with reasoning off passes 10 when the reply must be the JSON object alone and 121 when the last JSON object in its reply is graded. Incidents verified at the review budget, of 65: 57 for the analyst checkpoint, 56 for Ergo, 55 for Sol, 48 for Sonnet and 9 for that Qwen, or 49 with its last JSON object graded. So post-training took a 9B model with thinking off from 19 strict passes to 118, still below the large reasoning models. This is one seed of several serving configurations, with reasoning on and a larger token limit for the hosted reasoning models, and no controlled comparison. The table and its limits are in the project README under "Hosted models on draw B, zero-shot".

One scoring mistake is worth telling. Our first CTIBench baselines allowed 512 new tokens, and the released model, which explains at length, was cut off on all 1,000 CVSS answers. That would have set a bar any terse model clears. We raised the limit to 2,048 and rescored both baselines before the analyst checkpoint had a score.

## How to reproduce

Everything is in `projects/triage_rl_qwen35/` of the fork, `github.com/leotemtem/halo` on branch `work`, and its README lists every model, run, job ID and number.

- **Train the analyst stage:** `bash projects/triage_rl_qwen35/run_analyst_stage.sh 42`. It downloads the GRPO checkpoint at a pinned revision and the 3,319 rows, checks the rows against a pinned hash, trains and merges. One B200, 11 minutes. A retrain does not give the same weights byte for byte.
- **Train Stage 2:** `bash projects/triage_rl_qwen35/run_stage_two.sh 42`, with a vLLM rollout server started first as the script's header says. Two H200s, 30 minutes.
- **Train Stage 1 and Stage 1b from the released model, and rebuild the rows from their sources:** the commands are in the project README.
- **Score triage:** `python3 projects/triage_rl_qwen35/build_triage_data.py --fresh-eval-seed 2032 --fresh-eval-out /tmp/triage_eval/env_fresh2032.jsonl`, then `python3 projects/triage_rl_qwen35/eval_triage.py --model <model> --eval-data /tmp/triage_eval/env_fresh2032.jsonl --chat-template jinja-templates/qwen3/qwen3.5-native.jinja --seeds 42,43,44 --batch-size 16 --max-new-tokens 1536`. One GPU, no server.
- **Score the external benchmarks:** `python3 projects/triage_rl_qwen35/eval_external.py --model <model> --task cti_rcm --chat-template jinja-templates/qwen3/qwen3.5-native.jinja --out report.json`, and likewise `cti_vsp`, `cti_rcm_2021`, `cti_ate`, `cti_mcq` and `threat_intel_reasoning`.
- **The reports behind the tables** are in `projects/triage_rl_qwen35/reports/final` and `projects/triage_rl_qwen35/reports/extensions`.

Model: `LeoTem/qwen3.5-9b-soc-analyst`. Its parent: `LeoTem/qwen3.5-9b-alert-triage-grpo`. Stage 1b: `LeoTem/qwen3.5-9b-alert-triage-stage1b`. Training data: `LeoTem/halo-alert-triage-train`. Evaluation data, draw B: `LeoTem/halo-alert-triage-eval`.

## Platforms used

- **Modal.** Stage 1 and Stage 1b training, the supervised arm at three seeds, the analyst stage with the two attempts before it, and every evaluation, on one B200 a job in Halo's `blackwell-1.3.0` image. One evaluation check ran on an H200. From Dec 1 to Dec 12 Modal billed 178.91 USD of B200 time, about 23.9 GPU-hours, and 1.87 USD of H200 time, covered by credits. Of the B200 time, 106.08 USD is Dec 9 to Dec 12: the final protocol, three nine-minute training runs, one timed rerun and about 70 scoring jobs. We used Modal because one command gives a clean GPU in the Halo image with a shared volume for checkpoints and reports, which made it practical to score every checkpoint the same way. The calling code is `projects/triage_rl_qwen35/launch_modal.py` and `launch_modal_decision.py`.
- **HuggingFace Jobs.** Stage 2 GRPO: two H200s a run, one trainer in `hopper-1.3.0` and one vLLM server in `vllm-0.32.0-1.3.0`, in one network group. Five runs: three training seeds, one rerun and the 180-step run.
- **OpenRouter.** The zero-shot comparison against hosted models: five scored runs of 163 cases and three attempts lost to the account's rate limit, 8.64 USD in all. The calling code is `projects/triage_rl_qwen35/eval_triage_api.py`.
- **HuggingFace Hub.** The model, parent, Stage 1b and dataset repositories.

## Third-party materials

- `Qwen/Qwen3.5-9B`, the base model.
- `whitecircle/halo`, the training framework. Two kernel files from Halo commit `b88c7fa6` are copied unchanged, because that fix is later than our base commit and the model needs it to train on an H200.
- Training sources of the analyst stage: the NIST NVD 2025 CVE feed (public domain), the MITRE CWE catalogue 4.18, MITRE ATT&CK v20.1, SigmaHQ rules (Detection Rule License 1.1, authors credited in `reports/extensions/sigma_credits.json`), Splunk security content (Apache-2.0) and MITRE D3FEND 1.6.0 (MIT).
- Scored only, never trained on: CTIBench (`AI4Sec/cti-bench`, CC BY-NC-SA 4.0) and CyberSOCEval.
- `openai/gsm8k`: 250 test problems for the general check. No training data comes from it.
- Minerva, I2C-GRPO and OpenSec gave method ideas: deterministic verification, fixed-history pre-scoring and analyst workload accounting. We use no code or data of theirs.
- Coding agents: Claude Code (`claude-fable-5-2`), Codex (`gpt-6.2-sol`) and Antigravity (`gemini-4-neon`).

## Limits

The analyst checkpoint is a little worse at catalogue facts than the model it started from, and that broke a line of our own rule. On triage it matches its parent and does not beat it. It still dismisses some cases that needed a person, 6 of 138 on draw B. It has no score on the sealed final split. The triage data is synthetic and covers one alert type, one training seed stands behind each stage, and thinking is off throughout.
