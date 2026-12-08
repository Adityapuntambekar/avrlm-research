# Collaboration protocol: Claude Code ⇄ you ⇄ paper chat

Three parties, one source of truth per repo (`PROGRESS.md`).

| Who | Owns | Never does |
|---|---|---|
| **Claude Code** | Code, tests, experiment runs, `PROGRESS.md` | Edits paper text; invents numbers; skips acceptance tests |
| **Paper chat (Claude on claude.ai)** | Paper drafts, specs, reviewing HANDOFFs, deciding next phase | Assumes results it hasn't seen |
| **You** | Hardware, GPU runs, carrying HANDOFF blocks between the two, final decisions | — |

## Rules Claude Code follows (also written into each CLAUDE.md)

1. **One phase per session.** Start a fresh Claude Code session for each phase (or `/clear`). Long sessions lose track; the spec and PROGRESS.md carry memory instead.
2. **Session start ritual:** read `CLAUDE.md`, the current phase in `SPEC.md`, and the last 2 entries of `PROGRESS.md`. Nothing else until needed.
3. **Read narrowly.** Use grep / read line ranges; never dump whole large files or datasets into context. Use a subagent for wide searches.
4. **Plan, then build in small commits.** For each phase: write a 5–10 line plan into PROGRESS.md under "In progress", then implement task by task, committing after each green test (`git commit -m "A1.2: per-layer SynOps hooks"`).
5. **Acceptance tests are the definition of done.** A phase is done only when every acceptance check in SPEC.md passes; paste the command output summary into PROGRESS.md.
6. **Numbers come from files.** Every metric written to PROGRESS.md must point to the JSON/CSV it came from (`results/a3/semkitti_ann_seed0.json`). No estimated or remembered numbers.
7. **Checkpoint before context runs low.** If the session feels long (many files touched, >~60% context), stop, write the HANDOFF block, commit, and tell the user to start a new session. Use `/compact` only mid-task, never instead of a HANDOFF.
8. **Ask instead of guessing** when the spec is ambiguous, a dataset/licence step needs the user, or a result contradicts the spec's expectation. Write the question into PROGRESS.md "Open questions" too.
9. **Never weaken a test to make it pass.** If a test is wrong, explain why in PROGRESS.md and ask.
10. **Long runs** (training > 10 min): launch with a script that logs to `runs/<id>/log.txt` and writes results JSON at the end, so a later session can pick up the outcome without the run's chat context.

## HANDOFF block format (end of every phase or session)

```markdown
### HANDOFF — <phase id> — <date>
Status: DONE | PARTIAL | BLOCKED
What changed: <3–6 bullets, files + one line each>
Acceptance: <each check → PASS/FAIL + command used>
Key numbers: <metric = value (source file)>
Surprises / deviations from spec: <bullets or "none">
Open questions for paper chat: <bullets or "none">
Next: <phase id + first task>
```

## The loop

```
Claude Code session (one phase)
   → writes HANDOFF in PROGRESS.md, commits
You paste HANDOFF into the paper chat
   → chat checks numbers against the paper, updates paper draft,
     answers open questions, and (if needed) gives you a SPEC patch
You apply the SPEC patch (or paste it to Claude Code: "apply this spec patch")
   → next Claude Code session starts the next phase
```

## When something breaks badly

Paste into the paper chat: the HANDOFF (even if BLOCKED), the failing command, and the last ~40 lines of its output. Don't paste whole logs.
