# Fable task to remediate the Qwen3.5-9B defensive triage experiment

## The pivot

The Halo `ft-hf` project on private branch `work` moved from general defensive-security post-training to **multi-turn defensive alert triage** in commit `aa682eae`. The active project lives in `projects/triage_rl_qwen35/`. Use `Qwen/Qwen3.5-9B` and Halo. The model receives one alert, investigates with read-only telemetry tools, and returns `escalate`, `dismiss`, or `request_analyst_review` with citations to records it retrieved. The first experiment is synthetic cloud sign-in triage. DDoS incident reconstruction is a separate follow-up with its own traffic telemetry, labels, and evaluation.

Remediate the sign-in dataset, connect and verify the training and evaluation path, and compare the released model, supervised fine-tuning (SFT), and SFT followed by multi-turn GRPO. The question is whether reinforcement learning improves evidence-backed incident recall under a fixed analyst workload. Read `AGENTS.md` and `CLAUDE.md` before work. Preserve the existing uncommitted evaluator changes that sample failing traces.

## What the first run showed

The participant reported a completed Modal B200 evaluation of the released model on 80 synthetic cases, with decoding seeds 42, 43, and 44. The 240 episodes took 382 seconds at batch size 16. The mean composite grader score was 71.88% with a standard deviation of 0.63 percentage points. Verified incident recall was 91.67%, and the model referred 66.67% of alerts through escalation or review. It averaged 5.10 calls per episode with five tools and a six-call cap.

Missing or conflicting evidence was the weakest reported slice at 38.3%, followed by benign mobile roaming at 65.0%. In one inspected synthetic account-takeover case, Qwen retrieved adverse evidence and still dismissed the alert. Its rationale treated an untrusted ticket note as authoritative. This trace motivates a controlled test of how untrusted notes affect judgment.

These 80 cases are development data now. Save the original report and configuration as historical evidence. Report revised benchmarks separately and measure the new baseline before comparing it with trained checkpoints. The original runtime applies to one checkpoint under the original settings.

## Dataset remediation

- Build matched cases with the same visible alert and different underlying evidence. Cover a benign sign-in supported by corroborating records, an incident supported by independent evidence, and a case where records are missing or conflict and review is justified. Include benign lookalikes and cases with more than one valid investigation path.
- Keep the existing identity tools for the pilot. Compare call caps of three and four on development cases, then freeze the smallest budget that preserves a valid path for each intended case. Add cases where an early lookup reveals the identifier needed by a later lookup. Keep the final response turn independent of how many calls are available.
- Replace generator-only diagnosis strings and family-derived visible IDs with factual telemetry and opaque IDs. Keep legitimate upstream labels only where the modeled analyst would receive them. Keep reference dispositions, scenario families, and sufficient evidence sets in the grader. Design cases for realistic decisions and reachable evidence. Pick their difficulty using these criteria.
- Maintain disjoint splits by underlying scenario mechanism. Keep counterfactual variants and near-duplicates in the same split. Add fresh final evaluation families separate from both train and development. Use a normalized overlap check that masks randomized IDs, timestamps, and other superficial differences.
- Audit each reference disposition and evidence set through the same replay API and budget used in evaluation. Extend the audit beyond exact hashes and a single alert-only classifier. Check that the initial alert cannot reveal its family through identifiers, that at least one sufficient evidence path fits the budget, and that fabricated or unretrieved citations fail strict grading.
- If the contest permits untrusted-note robustness fixtures, pair a neutral note with an untrusted note while holding all other evidence and the expected outcome fixed. Scope the fixture to the model under test and follow the competition's rule on reviewer-directed content. Keep diagnostic traces private and summarize failure behavior in reports.

## Evaluation contract

Use **evidence-verified incident recall at a fixed analyst review budget** as the primary metric. Start from the existing 50% reporting point and confirm the cap on development data before freezing the protocol.

1. Build the review queue from actual model escalations and review requests. If the queue exceeds the cap, select up to the cap by predicted risk using a documented tie-break rule independent of labels. A smaller queue stays smaller.
2. Count a positive case in the numerator when it is queued, escalated, and passes strict evidence verification. Use all reference escalation cases as the denominator. Report uncapped analyst workload separately as the fraction sent to escalation or review. A review consumes capacity and can be analyzed separately as an incident referred without a verified escalation.
3. Preserve the old top-half risk-ranking result under an explicit name if useful. The current `compute_recall_at_workload` ranks all alerts, including dismissals, and can credit incidents without valid evidence. Label mean grader reward as composite score and report strict pass rate separately.
4. Compare the released model with an alert-only control and a scripted call-all-five or complete-evidence control on development data. Report disposition accuracy for the alert-only control because it cannot cite retrieved evidence. Use the full-evidence control as a diagnostic with its own retrieval conditions. Record distinct tools, the fraction of episodes that request all five where allowed, sufficient evidence retrieval, and the disposition after sufficient evidence is available. If both tool-using and full-evidence runs misjudge the same cases, improve the SFT supervision on judgment before adding tools.
5. Report per-family strict pass, false dismissal, false escalation, review requests, citation validity, evidence sufficiency, invalid or truncated responses, and call counts. For paired note cases, report disposition flips and false dismissals. Include per-case and per-seed outcomes where appropriate. Distinguish decoding seeds from independent training seeds.

Use development cases for decisions about prompts, budgets, rewards, hyperparameters, and checkpoints. Freeze those choices before running the final comparison. Compare checkpoints on identical final cases, tools, prompts, decoding settings, and budgets.

## Restore and run the Halo pipeline

- Use the documented Halo dataset split contract and preserve explicit family splits. Check every recipe against the current parser. The pushed YAMLs supply `eval_dataset`, which the checked-in common script arguments do not declare.
- Verify a small SFT run, select and record the actual saved checkpoint directory, and use `--adapter_dir` for the merge CLI. Confirm the merged checkpoint loads in the evaluator and rollout engine. Pass `--model` in every real evaluation invocation.
- Repair the environmental path before a full run. Put `max_turns` at the top level, use one rollout endpoint configuration, and use `rollout_max_tokens` for the generation budget. Verify repository code and rollout-to-trainer networking on the actual platform. Initialize native tool counters on reset and use Halo's `active_trajectory()` accessor so handlers resolve the correct replay session. Add an in-image test that registers the environment, resets an episode, executes a real read-only tool call against the fixture, and grades a final reply.
- Run base, LoRA SFT, and SFT followed by multi-turn GRPO as the main comparison. The current offline stage scores prewritten candidates and is inspired by I2C-GRPO. Keep it as an optional separate arm. If you include it in the main training chain, explicitly pass its checkpoint to both the rollout engine and the trainer, and document the lineage. The current environmental recipe and launcher start from SFT directly.
- Run the replay and grader checks, the project tests, and the required Halo checks in the image. Add a regression test where a dismissed high-risk incident earns zero verified recall, and another where a review uses queue capacity. Smoke-test one rollout and one optimizer step before scaling. Inspect the share of groups with varied rewards and verify that checkpoints can be loaded for eval. Use the existing private Modal B200 baseline path or an authorized training platform. Measure end-to-end times for the revised commands and record setup and per-checkpoint evaluation times.

## Deliverables

Deliver the versioned generator and split audit, the evaluator and controls, working recipes and checkpoint handoff, and a compact run report with exact commands, commit and dataset versions, hardware, seeds, decoding settings, and measured results. Include failures and incomplete stages with their specific blockers. Keep model evaluations reproducible from a clean checkout. Update `competition/SUBMISSION.md` and `competition/submission.yaml` together when the measured result and reproduce command are ready. Follow the competition publication rules and keep private run artifacts private pending the participant's publishing decision.
