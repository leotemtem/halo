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

Pending. The headline result is measured once on the sealed final split after the freeze and goes into `competition/submission.yaml` with this file. Dev results, the selection rules and their amendment are in `projects/triage_rl_qwen35/README.md`.

## How to reproduce

Training is `run.command` in the manifest: `bash projects/triage_rl_qwen35/run_stage_two.sh 42`, on two GPUs, with a vLLM rollout server started first as the script's header says. Scoring is `finetune.eval_command`, which builds the data and then scores the model named by `--model` at the seeds in `--seeds`.

## What it builds on

- Base model: `Qwen/Qwen3.5-9B`
- Training framework: `whitecircle/halo` (`competition` branch)
- Methodology inspired by Minerva for deterministic verification, by I2C-GRPO for fixed-history pre-scoring, and by OpenSec for analyst workload accounting.

## Limits

- The data is synthetic and covers one alert type. The model reads telemetry and recommends; it takes no action.
- With all the evidence placed in the prompt and no tools, the released model passes more dev rollouts than the trained one. The result is tool-using triage under a call budget with thinking off.
- One training seed is the candidate. Two more confirm the direction on the same dev set with a smaller lift.

## Acknowledgment

- Rules read and accepted by: `@leotemtem`, 2026-12-01
