# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-9B`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`
- Team lead: `@leotemtem`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-train `Qwen/Qwen3.5-9B` with Halo to triage synthetic cloud sign-in alerts. The model investigates an alert with five read-only telemetry tools under a three-call budget: `get_signin_history`, `get_device_record`, `get_approved_changes`, `get_ip_reputation` and `get_mfa_events`. It returns a disposition, which is `escalate`, `dismiss` or `request_analyst_review`, with a risk score and the evidence IDs it relies on. A deterministic grader passes a reply only when the disposition is right and the citations cover the deciding evidence.

Training has three stages: LoRA SFT on verified investigations, a supervised continuation on recovery investigations called Stage 1b, and Stage 2, sixty steps of multi-turn GRPO on Halo's environment trainer against a vLLM rollout server. Stage 2 is compared with Stage 1b and with a supervised continuation on the same sixty alerts, under rules fixed before it ran. The checkpoint is `LeoTem/qwen3.5-9b-alert-triage-grpo`.

## Result

Measured once on the sealed final split of 158 held-out cases, after the code freeze, at three evaluation seeds (474 rollouts, 171 of them incidents):

| Model | Incidents recalled at a 50% review budget, of 171 | Strict passes of 474 | Sent to an analyst, of 474 | Conflict or unresolved cases dismissed, of 150 |
|---|---|---|---|---|
| `Qwen/Qwen3.5-9B`, released | 41 (23.98%) | 50 | 255 | 0 |
| Stage 1b, supervised | 163 (95.32%) | 358 | 345 | 5 |
| Submitted checkpoint, Stage 1b plus GRPO | 163 (95.32%) | 363 | 336 | 6 |
| Supervised continuation on the same alerts | 164 (95.91%) | 348 | 335 | 6 |

The headline number in the manifest is recall at the review budget, 23.98% for the released model and 95.32% for the checkpoint. Stage 1b carries all of that recall gain: it recalls the same 163. GRPO's dev gain over Stage 1b, +16 strict passes of 291, did not replicate on final: +5 of 474, with a 95% group bootstrap interval of -3 to 13 and an exact paired p of 0.34 over 40 alert groups. On strict passes GRPO leads a supervised continuation with the same exposure by 15 (p = 0.025). No model answered `dismiss` on an incident; the released model's low recall comes from replies that were cut off or did not parse (44.51% of its replies, 65 of its 171 incident rollouts). All numbers, the other runs of the protocol and the dev results are in `projects/triage_rl_qwen35/README.md`.

## How to reproduce

- **Training** is `run.command` in the manifest: `bash projects/triage_rl_qwen35/run_stage_two.sh 42`. It trains Stage 2 only, from the published Stage 1b checkpoint `LeoTem/qwen3.5-9b-alert-triage-stage1b`, which it downloads and checks against pinned hashes. It needs two GPUs: one for the trainer and one for a vLLM rollout server, started first as the script's header says. On two H200s it took 30 minutes.
- **Stage 1 and Stage 1b** are not part of that command. We asked the organizers whether a retrain may start from the published Stage 1b checkpoint and had no answer by the freeze, so the commands that build both from `Qwen/Qwen3.5-9B` are in `projects/triage_rl_qwen35/README.md` under "Reproducing it".
- **A retrain will not give the submitted adapter byte for byte**, because the server samples the rollouts. On dev's 291 rollouts the submitted checkpoint passes 257 strictly, one rerun of the command 253, two other training seeds 254 and 250, and Stage 1b 241.
- **Scoring** is `finetune.eval_command`, which builds the data and then scores the model named by `--model` on the final split at the evaluation seeds in `--seeds`. It runs on one GPU with no server. What is scored on the final split, and how it is reported, was fixed on 2026-12-10 and is in the project README under "Frozen on 2026-12-10".
- **Hardware.** Stage 2 GRPO trained on two H200s on HuggingFace Jobs; Stage 1, Stage 1b and the supervised arm trained on one B200 on Modal. Every reported score was measured on one B200 on Modal, except one check of one evaluation seed on an H200, which is labelled where it appears. One evaluation seed draws different samples on the two GPU types, so counts move by a few rollouts between them.

The names of every model, run, platform and job are in the table "What is what" at the top of `projects/triage_rl_qwen35/README.md`.

## What it builds on

- Base model: `Qwen/Qwen3.5-9B`
- Training framework: `whitecircle/halo` (`competition` branch)
- Two kernel files from Halo commit `b88c7fa6`, copied unchanged into `projects/triage_rl_qwen35/hopper_kernels`, because that fix is later than the base commit and the model needs it to train on an H100 or H200.
- `openai/gsm8k`: 250 test problems for a general-capability check. No training data comes from it.
- Methodology inspired by Minerva for deterministic verification, by I2C-GRPO for fixed-history pre-scoring, and by OpenSec for analyst workload accounting.

## Limits

- The data is synthetic and covers one alert type. The model reads telemetry and recommends; it takes no action.
- On the final split the GRPO stage is not shown to add to Stage 1b, and every fine-tuned model dismisses the same two conflict cases that the reference sends to an analyst, the checkpoint in 6 of 6 rollouts.
- With all the evidence placed in the prompt and no tools, the released model passes more dev rollouts than the trained one; on final the trained one leads. The result is tool-using triage under a call budget with thinking off.
- One training seed is the submitted checkpoint. Two more confirm the direction on the same dev set with a smaller lift, and a 180-step run was tried under a rule set beforehand and not adopted.

## Acknowledgment

- Rules read and accepted by: `@leotemtem`, 2026-12-01
