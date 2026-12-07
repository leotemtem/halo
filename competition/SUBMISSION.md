# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-9B`
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a
- Best-use tracks: none listed yet. Every platform used is listed in the writeup before `final_review: true`.
- Team lead: `@leotemtem`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-train `Qwen/Qwen3.5-9B` with Halo to triage synthetic cloud sign-in alerts. The model investigates an alert with five read-only telemetry tools under a three-call budget: `get_signin_history`, `get_device_record`, `get_approved_changes`, `get_ip_reputation` and `get_mfa_events`. It returns a disposition, which is `escalate`, `dismiss` or `request_analyst_review`, with a risk score and the evidence IDs it relies on. A deterministic grader passes a reply only when the disposition is right and the citations cover the deciding evidence.

Training has three stages: LoRA SFT on verified investigations, a supervised continuation on recovery investigations (Stage 1b), and sixty steps of multi-turn GRPO on Halo's environment trainer against a vLLM rollout server (Stage 2). Stage 2 is compared with Stage 1b and with a supervised continuation on the same sixty alerts, under rules fixed before it ran. The checkpoint is `LeoTem/qwen3.5-9b-alert-triage-grpo`.

## Result

Pending. The headline result is measured once on the sealed final split after the freeze and goes into `competition/submission.yaml` with this file. Dev results, the selection rules and their amendment are in `projects/triage_rl_qwen35/README.md`.

## How to reproduce

Pending the organizers' answer on how the timed rerun applies to a post-training track. The scoring command is `finetune.eval_command` in the manifest, run after `python3 projects/triage_rl_qwen35/build_triage_data.py`.

## What it builds on

- Base model: `Qwen/Qwen3.5-9B`
- Training framework: `whitecircle/halo` (`competition` branch)
- Methodology inspired by Minerva (deterministic threat-intel verification), I2C-GRPO (fixed-history next-action pre-scoring), and OpenSec (analyst workload and false-positive accounting).

## Limits

- The data is synthetic and covers one alert type. The model reads telemetry and recommends; it takes no action.
- With all the evidence placed in the prompt and no tools, the released model passes more dev rollouts than the trained one. The result is tool-using triage under a call budget with thinking off.
- One training seed is the candidate. Two more confirm the direction on the same dev set with a smaller lift.

## Acknowledgment

- Rules read and accepted by: `@leotemtem`, 2026-12-01
