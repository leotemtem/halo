# Teaching Qwen3.5-9B to triage sign-in alerts, and what reinforcement learning added

Draft of the writeup for the Halo Competition, track `ft-hf`, best-use track `modal`. Team lead: @leotemtem

## What we did and why

A security analyst who gets a sign-in alert looks up a few records, decides whether the account is compromised, and writes down which records decided it. Most alerts are benign, and the ones that are not have to reach a person. We post-trained `Qwen/Qwen3.5-9B` with Halo to do the first pass of that job.

The model gets one cloud sign-in alert and five read-only tools: sign-in history, the device record, approved changes, IP reputation and MFA events. It may make three calls. Then it answers `escalate`, `dismiss` or `request_analyst_review`, with a risk score and the IDs of the records it relies on. A deterministic grader passes a reply only when the disposition is right and the cited records are enough to decide the case. The model reads telemetry and recommends. It takes no action.

We wanted to know two things. Can a 9B model learn this from a few hundred examples? And does multi-turn reinforcement learning on Halo's environment trainer add anything over supervised training on the same alerts?

## The data

The data is synthetic and generated in code; no model wrote any of it. Each label follows from the records: a runbook reads every tool response as a compromise indicator, a legitimising record, an unresolved record or neutral, and two independent readings decide the alert. Cases come in groups that share one visible alert over different records, so the alert text alone never gives the answer. Some cases carry an untrusted note that argues for escalation or dismissal, paired with a twin that has a neutral note.

Train, dev and final decide their cases with disjoint mechanisms: 399, 97 and 158 cases. The final split was sealed. We scored it once, after freezing the code, with no threshold and nothing chosen on it.

## Method

Training has three stages, all LoRA adapters trained with Halo.

1. **Stage 1.** SFT on 399 verified investigations, 3 epochs.
2. **Stage 1b.** A second SFT on 609 reference and recovery investigations, 2 epochs. Recovery rows show what to do after a lookup that did not settle the case.
3. **Stage 2.** 60 steps of multi-turn GRPO from Stage 1b on Halo's environment trainer, against a vLLM rollout server that receives the trainer's weights after each step. One alert a step, 8 rollouts an alert, rollout temperature 0.8, learning rate 1e-5 on a cosine schedule. The reward is the grader. A lookup earns nothing for being made.

Before any Stage 2 run we wrote down the rules: which saves are eligible, the paired test against Stage 1b that respects alert groups, and its threshold. We also trained a control, a supervised continuation from Stage 1b on the same 60 alerts in the same order, so that GRPO is compared with supervised training at matched exposure.

The metric fixed at the start is verified incident recall at a 50% review budget: the share of real incidents that the model escalates with sufficient evidence, when an analyst can look at half of the alerts. Strict passes, the count of fully correct replies, are reported beside it.

## Results

On dev, GRPO step 60 passed 257 of 291 rollouts strictly against Stage 1b's 241, the only save under the pre-set threshold (p = 0.0078). Two more training seeds gave +13 and +9. That made it the submitted checkpoint.

The sealed final split, 158 cases at three evaluation seeds, 474 rollouts of which 171 are incidents:

| Model | Incidents recalled at a 50% review budget, of 171 | Strict passes of 474 | Sent to an analyst, of 474 | Conflict or unresolved cases dismissed, of 150 |
|---|---|---|---|---|
| `Qwen/Qwen3.5-9B`, released | 41 (23.98%) | 50 | 255 | 0 |
| Stage 1b, supervised | 163 (95.32%) | 358 | 345 | 5 |
| Submitted checkpoint, Stage 1b plus GRPO | 163 (95.32%) | 363 | 336 | 6 |
| Supervised continuation on the same alerts | 164 (95.91%) | 348 | 335 | 6 |

Three things to read from it.

**Post-training works.** Recall goes from 23.98% to 95.32%. The released model's trouble is the format and the budget: 44.51% of its replies did not parse and 19.62% ran to the token cap. No model answered `dismiss` on an incident.

**Reinforcement learning did not add to its supervised parent.** Stage 1b recalls the same 163 incidents, at every seed. The dev gain on strict passes, +16 of 291, did not replicate on final: +5 of 474, with a 95% group bootstrap interval of -3 to 13 and an exact paired p of 0.34. So the answer to our second question is no, on this evidence.

**GRPO was the safer way to keep training.** The supervised continuation fell 10 strict passes below Stage 1b, and GRPO leads it by 15 (p = 0.025), as it led by 21 on dev. On recall the supervised arm is one incident rollout ahead.

There is one failure we did not see before final. Every fine-tuned model dismisses the same two conflict cases, which the reference sends to an analyst: the submitted checkpoint in 6 of 6 rollouts and Stage 1b in 5 of 6. In both, the legitimising record is a `paw_checkout` device record, a rule that only the final split uses, set against a compromise indicator from another source. Dev and a second validation set showed no such dismissal for the checkpoint.

Other checks on final: at temperature 0 the three models pass 21, 118 and 121 of 158. With all the evidence placed in the prompt and no tools they pass 299, 321 and 334 of 474. On 250 GSM8K test problems they solve 232, 235 and 237, so general ability was not damaged.

We also tried a longer run. Under a rule written before it ran, a 180-step GRPO run scored +16 strict passes of 924 over the checkpoint on a second validation set of 308 new cases, p = 0.094 where the rule asked for 0.05. We kept the 60-step checkpoint and report the run as no demonstrated gain.

## How to reproduce

Everything is in `projects/triage_rl_qwen35/` of the fork, and its README lists every model, run, job ID and number.

- **Train Stage 2:** `bash projects/triage_rl_qwen35/run_stage_two.sh 42`, with a vLLM rollout server started first as the script's header says. It downloads the Stage 1b checkpoint, checks it against pinned hashes and trains 60 steps. Two H200s, 30 minutes. A retrain does not give the same adapter byte for byte, because the server samples the rollouts: one rerun scored 253 on dev where the submitted checkpoint scored 257.
- **Train Stage 1 and Stage 1b from the released model:** the commands are in the project README under "Reproducing it".
- **Score:** `python3 projects/triage_rl_qwen35/build_triage_data.py --out-dir /tmp/triage_eval`, then `python3 projects/triage_rl_qwen35/eval_triage.py --model <model> --eval-data /tmp/triage_eval/env_final.jsonl --chat-template jinja-templates/qwen3/qwen3.5-native.jinja --seeds 42,43,44 --batch-size 16 --max-new-tokens 1536`. One GPU, no server.
- **The reports behind the table** are in `projects/triage_rl_qwen35/reports/final`, with every rollout's outcome.

Model: `LeoTem/qwen3.5-9b-alert-triage-grpo`. Stage 1b: `LeoTem/qwen3.5-9b-alert-triage-stage1b`. Training data: `LeoTem/halo-alert-triage-train`.

## Platforms used

- **Modal.** Stage 1 and Stage 1b training, the supervised arm at three seeds and every evaluation, on one B200 a job in Halo's `blackwell-1.3.0` image. One evaluation check ran on an H200. From Dec 1 to Dec 8 Modal billed 72.83 USD of B200 time, about 9.7 GPU-hours, and 1.87 USD of H200 time, covered by credits. The scoring of Dec 9 and 10 is not in those amounts. We used Modal because one command gives a clean GPU in the Halo image with a shared volume for checkpoints and reports, which made it practical to score every checkpoint the same way. The calling code is `projects/triage_rl_qwen35/launch_modal.py`.
- **HuggingFace Jobs.** Stage 2 GRPO: two H200s a run, one trainer in `hopper-1.3.0` and one vLLM server in `vllm-0.32.0-1.3.0`, in one network group. Five runs: three training seeds, one rerun and the 180-step run.
- **HuggingFace Hub.** The model, Stage 1b and dataset repositories.

## Third-party materials

- `Qwen/Qwen3.5-9B`, the base model.
- `whitecircle/halo`, the training framework. Two kernel files from Halo commit `b88c7fa6` are copied unchanged, because that fix is later than our base commit and the model needs it to train on an H200.
- `openai/gsm8k`: 250 test problems for the general check. No training data comes from it.
- Minerva, I2C-GRPO and OpenSec gave method ideas: deterministic verification, fixed-history pre-scoring and analyst workload accounting. We use no code or data of theirs.
- Coding agents: Claude Code (`claude-fable-5-2`), Codex (`gpt-6.2-sol`) and Antigravity (`gemini-4-neon`).

## Limits

The data is synthetic and covers one alert type. One training seed is the submitted checkpoint. Thinking is off throughout. And on held-out rule combinations the model can dismiss a case that needed a person, which is the first thing we would work on next.
