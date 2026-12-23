# Research continuity instructions

## New standalone research

For the new Transolver mesh-robustness research, read these files before acting:

1. [Research plan and cold-start entry point](research/transolver-mesh-robustness/PLAN.md).
2. [Current state, decisions and chronological journal](research/transolver-mesh-robustness/JOURNAL.md):
   read the current-state section and the latest entries before choosing an action.

This is a new research project, not an extension of the existing paper. The legacy
paper, experiment handoff and research log do not define its objectives, protocol,
baseline or next action. Do not delete or rewrite legacy work. Reuse existing code
only after checking its suitability and recording the provenance and decision.
These instructions do not redirect an explicit request to maintain legacy work.

## Execution boundary

The initial handoff is documentation only. Do not download data, implement research
code, launch training or run experiments until the user explicitly starts the new
research in a fresh conversation. Once started, follow the plan's staged gates;
a request to start is not permission for an unbounded download or training job.
Do not silently resume an old plan or treat a proposed experiment as completed.

## Mandatory research record

Maintain the new project's journal throughout all future research:

- Record each material event, source inspection, data or code change, experiment,
  failure, interruption, result, decision and change of direction.
- Explain the question, rationale, evidence, alternatives, assumptions and
  uncertainty. For decisions, state the scope, consequences and revisit condition.
- Record failed approaches and negative results, not just successes. Distinguish
  an observed failure from a suspected cause. Record attempted remedies and whether
  checks actually verified them.
- Identify data revisions, case IDs, mesh levels, split/config/code revisions,
  seeds, environment, commands, actual resource use and artifact locations when
  relevant. Save machine-readable run records when experiments begin.
- Never describe a download, check or experiment as successful without inspecting
  its result. Mark unexecuted commands as planned, and interrupted runs as partial.
- Preserve historical entries. Append corrections or superseding decisions rather
  than silently rewriting past conclusions; never fabricate dates or measurements.
- Update the journal's current-state section with the last completed action,
  pending/running work, blockers, next exact action and anything requiring approval.
  Update the plan when the agreed scope or protocol changes and cite the journal
  decision that caused the change.
- Record progress before starting the next material stage, after failures and
  material decisions, and before ending a session. Do not rely on conversation
  memory, temporary files or an unsaved checklist for continuity.

Use the journal templates. Every future session must leave enough persistent
context that another session can continue without repeating work or guessing.

## Scientific and engineering safeguards

Do not assume Transolver is mesh-sensitive or that a proposed modification helps.
Separate model error, cross-mesh consistency and CFD-reference differences.
Prevent case/shape leakage, use validation for selection, and reserve confirmatory
test data. Disclose any reuse of an inspected test set for exploration.

Keep changes focused and preserve existing workflows. For modified Python files,
run `uv run ruff check --fix`, `uv run ruff format`, `uv run ty check`, and focused
tests; record exact commands and outcomes. Do not run these Python tools against
Markdown or launch experiments as a documentation check.
