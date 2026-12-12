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

We post-train `Qwen/Qwen3.5-9B` with Halo into a first-pass security analyst. It started as a model for one job, triaging synthetic cloud sign-in alerts, and the last stage widens it to other defensive work.

For an alert the model has five read-only telemetry tools and a three-call budget: `get_signin_history`, `get_device_record`, `get_approved_changes`, `get_ip_reputation` and `get_mfa_events`. It returns `escalate`, `dismiss` or `request_analyst_review`, with a risk score and the evidence IDs it relies on. A deterministic grader passes a reply only when the disposition is right and the citations cover the deciding evidence.

Training has four stages, all LoRA adapters trained with Halo:

1. **Stage 1 and Stage 1b.** SFT on verified investigations, then on recovery investigations.
2. **Stage 2.** Sixty steps of multi-turn GRPO on Halo's environment trainer against a vLLM rollout server. Its checkpoint, `LeoTem/qwen3.5-9b-alert-triage-grpo`, was the submitted model until 2026-12-12.
3. **Analyst stage.** One more SFT on 3,319 rows: the GRPO checkpoint's own graded investigations replayed so triage is kept, detection questions from Sigma, Splunk and D3FEND, CVE-to-CWE and CVSS v3.1 rows from the NVD 2025 feed, and ATT&CK technique extraction. Its checkpoint, `LeoTem/qwen3.5-9b-soc-analyst`, is the judged model.

## Result

Triage, on a fresh draw of 163 cases (draw B) scored once after the checkpoint was locked, at three evaluation seeds:

| Draw B, 489 rollouts | Released | GRPO checkpoint | Analyst checkpoint |
|---|---|---|---|
| Incident recall at a 50% review budget | 26.66% | 84.62% | 88.72% |
| Strict passes | 57 | 350 | 354 |
| Alerts sent to an analyst | 286 | 351 | 361 |
| Conflict or unresolved cases dismissed, of 138 | 0 | 15 | 6 |
| Incidents dismissed, of 195 | 0 | 0 | 0 |

Other defensive tasks, on external benchmarks that are scored and never trained on:

| Benchmark | Released | GRPO checkpoint | Analyst checkpoint |
|---|---|---|---|
| CTIBench CVE to CWE, correct of 1,000 | 627 | 623 | 689 |
| CTIBench CVSS v3.1, exact score of 1,000 | 136 | 200 | 397 |
| CTIBench CVSS, deviation on the 680 rows all three answered | 1.68 | 1.78 | 1.47 |
| CTIBench technique extraction, F1 on 60 texts | 0.40 | 0.48 | 0.50 |
| CyberSOCEval threat-intelligence reasoning, of 588 | 281 | 274 | 288 |
| CTIBench multiple-choice quiz, of 2,500 | 1,781 | 1,761 | 1,737 |
| GSM8K general check, of 250 | 232 | 237 | 235 |

The headline number in the manifest is recall at the review budget on draw B, 26.66% for the released model and 88.72% for the analyst checkpoint. On triage the analyst checkpoint is level with the GRPO checkpoint: 4 more strict passes of 489, 8 more incidents recalled, 9 fewer ambiguous cases dismissed and 10 more alerts queued. What the last stage adds is the vulnerability, technique and threat-intelligence work in the second table.

The quiz row is a loss, and it broke a rule we wrote before training: the run was to replace the GRPO checkpoint only if the quiz stayed at or above 1,756. It scored 1,737. The participant saw the full table and chose the analyst checkpoint anyway. Two earlier extension runs failed their own rules and were not adopted. All of this, with every number, is in `projects/triage_rl_qwen35/README.md`.

The sealed final split was scored once, on 2026-12-10, for the GRPO checkpoint: recall 23.98% for the released model and 95.32% for the checkpoint. It is never scored again, so the analyst checkpoint has no number on it.

## How to reproduce

- **Training** is `run.command` in the manifest: `bash projects/triage_rl_qwen35/run_analyst_stage.sh 42`. It trains the analyst stage only. It downloads the GRPO checkpoint at a pinned revision and the 3,319 training rows, checks the rows against a pinned hash, trains two epochs and merges. One GPU; 11 minutes on a B200 from a clean start.
- **The earlier stages** each have a command. `bash projects/triage_rl_qwen35/run_stage_two.sh 42` trains the GRPO checkpoint from the published Stage 1b checkpoint, with two GPUs and a vLLM rollout server. The commands for Stage 1 and Stage 1b are in the project README under "Reproducing it".
- **The training rows** are built by `build_replay_data.py`, `build_detection_data.py` and `build_analyst_data.py`. The 323 replay rows are written by our own GRPO checkpoint and kept only when the grader passes them; no model writes any other row.
- **A retrain will not give the same weights byte for byte.** A timed rerun of the command reached evaluation losses of 0.167 and 0.186 where the scored run reached 0.169 and 0.189. On draw A its model passed 365 of 483 rollouts strictly where the scored checkpoint passed 380 and the GRPO checkpoint 364, and dismissed 26 conflict or unresolved cases where the scored checkpoint dismissed 20, the cap the run's rule had set. So expect a retrain's triage near the GRPO checkpoint's level. The rerun's model was not scored on draw B or on the external benchmarks.
- **Scoring** is `finetune.eval_command`, which writes draw B and scores the model named by `--model` with the frozen evaluator. The external benchmarks are scored by `eval_external.py`; the manifest's notes give the line.
- **Hardware.** The analyst stage trained on one B200 on Modal, and every score of its checkpoint was measured there. Stage 2 GRPO trained on two H200s on HuggingFace Jobs.

## What it builds on

- Base model: `Qwen/Qwen3.5-9B`
- Training framework: `whitecircle/halo` (`competition` branch), and two kernel files from Halo commit `b88c7fa6`, copied unchanged into `projects/triage_rl_qwen35/hopper_kernels`.
- Training sources for the analyst stage: the NIST NVD 2025 CVE feed, the MITRE CWE catalogue 4.18, MITRE ATT&CK v20.1, SigmaHQ rules (Detection Rule License 1.1, authors credited in `reports/extensions/sigma_credits.json`), Splunk security content (Apache-2.0) and MITRE D3FEND 1.6.0.
- Scored only: CTIBench (`AI4Sec/cti-bench`), CyberSOCEval and 250 GSM8K test problems. Every CVE and software page CTIBench scores is excluded from training.
- Methodology inspired by Minerva, I2C-GRPO and OpenSec.

## Limits

- The analyst checkpoint is slightly worse at catalogue facts than the model it started from, and that failed a line of our own rule.
- On triage it matches the GRPO checkpoint; it does not beat it. Draw A, used to select the run, had shown a lead that the clean draw B does not repeat.
- Large hosted models with reasoning do the triage task better zero-shot: on the same 163 cases at one seed, `amazon/ergo-1.0` passes 142 strictly, `openai/gpt-6.2-sol` 132 and `anthropic/claude-sonnet-5.5` 130, against 118 for the analyst checkpoint. Incidents verified at the review budget, of 65: 57 for the analyst checkpoint, 56, 55 and 48. The hosted models ran with reasoning on and a larger token limit, so this is a reference point and no controlled comparison.
- It still dismisses some conflict or unresolved cases that the reference sends to a person: 6 of 138 on draw B.
- The triage data is synthetic and covers one alert type. The model reads and recommends; it takes no action.
- One training seed. Thinking is off throughout.

## Acknowledgment

- Rules read and accepted by: `@leotemtem`, 2026-12-01
