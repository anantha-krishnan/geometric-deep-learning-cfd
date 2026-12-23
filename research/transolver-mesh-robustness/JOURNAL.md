# Research journal: Transolver under mesh changes

## Current state - refresh at every session handoff

| Item | State |
| --- | --- |
| Project | New standalone research; not continuation of the old paper |
| Execution status | NOT STARTED; documentation handoff only |
| Current stage | Stage 0: planning and persistent handoff |
| Last completed action | Created the plan, journal and agent rules; verified documentation structure, local links and text hygiene (E002) |
| Active jobs | None started by this research handoff |
| Research data downloads | None performed for this new project |
| Research implementation | None |
| Experiments/checkpoints/results | None for this new project; legacy results are not new evidence |
| Starting dataset | Multi-fidelity Airfoil, provisional pending Stage 1 |
| Split/levels/seeds | Not frozen; 96/16/40 physical cases is only a provisional scale |
| Blockers | No technical blocker established; awaiting explicit fresh-conversation start |
| Next exact action | After the user starts: read AGENTS.md and PLAN.md; inspect/pin candidate documentation, paper, metadata and baseline code; log verified settings and unresolved questions before selecting a small development download |
| Approval boundary | Do not start research now; no full download, new mesh/solve, training or architecture implementation |

This table is a mutable summary, not a replacement for the append-only history.
Update it after each material action and before ending a session.

## Recording rules

1. Follow [the persistent instructions](../../AGENTS.md) and [the plan](PLAN.md).
2. Append material events as they happen, including investigations that fail or
   produce no improvement. Record why a next action was chosen.
3. Distinguish user requirements, source-reported facts, local observations,
   hypotheses, decisions and unverified assumptions.
4. Root causes need evidence. If only suspected, label them suspected and state
   the check that could confirm or refute them.
5. Preserve old entries. Correct mistakes in a new linked entry; do not rewrite
   earlier measurements or turn a proposal into a retrospective success.
6. Record exact commands and evidence paths when work is performed. Examples
   and unexecuted commands must say "planned" and must not imply a result.
7. Log each decision's alternatives, scope, consequences and revisit condition.
8. Use local date/time with timezone for new events; do not invent exact times
   for retrospective summaries. IDs below are local to this new project.
9. Keep logs readable: summarize long console output and link its saved path.
   Keep machine-readable metrics/configuration with the eventual run artifacts.
10. Before the next stage or a session exit, refresh current state, record
    pending/running work and identify the next exact action and needed approvals.

## 2026-12-23 - E001: Initial documentation-only handoff

**Type:** user-directed planning and retrospective conversation summary.
**Timing:** created on the stated date; no exact earlier event times inferred.

### User requirements and context

- Treat this as new research. The user considers the existing paper unhelpful;
  do not plan additions to it or inherit its experimental agenda.
- Persist a complete research plan in this repository for cold-start sessions.
- Require future sessions to record events, decisions, failures, causes or
  suspected causes, attempted fixes and changes of direction.
- Do not begin the research yet. The user will start it in a fresh conversation.
- Prior discussions established limited compute, no user-generated CFD meshes,
  preference for a consistent 2D workflow and openness to physics beyond airflow.

### Prior discussion carried forward as context, not new measurements

- Public documentation was searched for already-solved paired mesh levels.
- Multi-fidelity Airfoil was proposed as the first candidate because it combines
  2D fields, native mesh information, several levels, varying shapes and loads
  with selective case/level downloads.
- MS-COFD-2DSL was retained as the strongest non-airfoil flow alternative.
- The suggested first comparison is medium-level training followed by evaluation
  on coarse/medium/finer levels of held-out cases.
- Point-density-aware aggregation, weighted losses and load-aware training are
  possible future hypotheses, NOT selected modifications or proven improvements.
- No binary dataset inspection, compute feasibility measurement, independent
  baseline reproduction or confirmed new research result has been established.

### Repository observations for the handoff

- Existing legacy handoff and research log already describe separate older work.
  They remain unchanged and are not this project's authoritative state.
- The initial worktree inspection reported no tracked or untracked changes.
- The existing project manifest uses uv with Ruff and ty development tools.
  No dependency or runtime changes are needed for this documentation handoff.
- New research documentation is isolated in this directory; the root agent
  instructions make the plan and journal discoverable to future conversations.

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D001 | Establish independent research; preserve legacy work | Explicit user direction; continuing or rewriting the old paper was rejected | All new research; revisit only if the user changes scope |
| D002 | Documentation only in this session | User will start in a fresh conversation | No dataset download, research implementation or experiment until explicitly started |
| D003 | Use precomputed published solutions; prefer genuine 2D | Compute/meshing constraints and consistent workflow | Revisit only with user agreement; no assumed mesh-generation step |
| D004 | Begin by auditing Multi-fidelity Airfoil | Reported paired levels, field/load metadata and selective downloads | Provisional; switch or narrow claims if numerical settings, quality, access or resources fail a gate |
| D005 | Measure an unchanged baseline before designing a modification | Avoid assuming a weakness or confounding changes | Mandatory before claiming an architectural improvement |
| D006 | Keep a chronological failure-inclusive journal and current-state handoff | Conversation context is insufficient for end-to-end research | Mandatory throughout; append corrections instead of hiding history |
| D007 | Treat reduced counts and three selected levels as provisional | Hardware, valid pairing and grouping have not been verified | Freeze only after audit and pilot; do not inherit old case membership |
| D008 | Separate exploratory diagnosis from confirmatory testing | Repeated test-driven design invalidates an untouched-test claim | Freeze before comparison; disclose contamination and reserve a new test if needed |

### Risks and unresolved questions

- Does the candidate change only the mesh, or also wall treatment/numerics?
- Are fixed-iteration solutions converged sufficiently for the proposed claims?
- Can reference forces be reproduced from the clipped native export?
- Which original Transolver variant/output configuration is feasible and suitable?
- How much GPU memory, runtime and storage are actually available?
- How will shape identities, quadrature, common-domain interpolation and extreme
  geometry splits be defined without leakage or new confounds?
- Is a possible improvement already covered by existing work? The candidate
  already has a published Transolver/multi-fidelity baseline.

### Outcome and stop point

The handoff specifies Stages 1-9, their outputs and gates. Research execution
remains unstarted. There are no new numerical results or research failures to
report. The next session must obtain the user's start request and begin at the
dataset audit, not at training.

## 2026-12-23 - E002: Documentation validation and session stop

**Type:** documentation validation, not a research experiment.

- Added only the root agent instructions, this journal and the standalone plan.
  Existing paper, legacy plans/logs, source code and dependencies were untouched.
- A PowerShell check passed for all three new Markdown files: existing local
  link targets (8 links), Stages 1-9, balanced code fences, ASCII content,
  no trailing whitespace and final newlines. The command exited with code 0.
  Web links were preserved from prior source review, not revalidated in this
  documentation-only session.
- `git -C 'D:\Workspaces\github\geometric-deep-learning-cfd' --no-pager diff --check`
  passed. Because the files are new/untracked, their text hygiene was checked
  explicitly by PowerShell rather than relying on that Git check alone.
- `git -C 'D:\Workspaces\github\geometric-deep-learning-cfd' --no-pager status --short`
  showed only the new agent instructions and research directory as untracked.
- Python lint/type checks and runtime tests were not applicable: only Markdown
  documentation was added. No research command, download or training was run.
- No documentation failure or failed remedy occurred. No commit was created.
- **Decision:** stop after persisting the handoff, as requested (D002). Current
  state remains NOT STARTED; the next action requires the fresh start request.

## Templates for future entries - not executed events

### Event template

```text
YYYY-MM-DD HH:MM timezone - E###: Short title
Type: source review / data audit / implementation / experiment / failure / handoff
Stage and linked hypothesis/decision/run:
Question and why this action:
Inputs and provenance: source/data/code/config/split revisions; case IDs and levels
Action: exact executed command(s), environment, times, status/exit code
Observed evidence: inspected outputs, metrics, resource use, artifact paths
Interpretation: what is supported; assumptions; what remains unknown
Failure or unexpected result: symptom and scope; observed vs suspected cause
Remedy: attempted change and verification; failed remedies retained
Decision: selected option, alternatives, rationale, trade-offs, revisit condition
Next exact action:
Current-state table updated:
```

### Experiment record checklist

```text
Run ID / parent baseline / hypothesis:
Status: planned / running / completed / failed / interrupted / excluded
Dataset, code, dirty-patch, split and configuration provenance:
Case/geometry IDs; mesh levels; train/validation/test role:
Seeds; architecture; inputs/targets; normalization; loss; physical weights:
Optimizer; schedule; stopping rule; checkpoint-selection rule:
Exact command; environment; hardware; timestamps:
Expected budget vs actual completed steps/time/memory/storage:
Checkpoint, history, per-case metrics, predictions and figure paths:
Correctness checks and actual outcomes:
Primary and secondary results; regressions; seed variability:
Test exposure / contamination:
Decision and rationale; limitations; next action:
```

### Session-end checklist

```text
Completed and verified:
Changed files and artifact locations:
Unsuccessful attempts, suspected causes and remaining blockers:
Running jobs: IDs, purpose, output paths and continuation/stop instructions:
New/superseded decisions:
Current protocol/split/config revisions:
Next exact action and any user approval needed:
Current-state table refreshed; history appended; plan amendments linked:
```
