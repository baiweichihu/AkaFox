---
name: codebuddy-pm-handoff
description: >-
  Project-manager handoff and code-review workflow for delegating implementation
  tasks to DeepSeek via the local `codebuddy` CLI inside AkaFox while keeping
  strict file ownership, model cost control, and verification discipline.
---

# CodeBuddy (DeepSeek) PM Handoff Workflow

Use this workflow whenever Antigravity acts as the **Project Manager Assistant** and delegates coding tasks to DeepSeek through the local `codebuddy` CLI.

## Hard Constraints (Always Enforce)

1. **MANDATORY MODEL PINNING**:
   - Every `codebuddy` invocation **MUST** pass `--model deepseek-v4.1-flash`.
   - **NEVER** omit `--model` or use any other model ID (to prevent draining the user's quota/balance).
2. **NO VISUAL / SVG / UI WORK FOR DEEPSEEK**:
   - **NEVER** delegate SVG artwork, icons, visual styling, CSS aesthetics, or layout/UI design to DeepSeek.
   - Antigravity owns all UI/SVG/CSS/graphics tasks (plus quick/simple fixes directly). DeepSeek is scoped strictly to backend Python logic, data/API logic, and tests.
3. **NO CONCURRENT SAME-FILE EDITS**:
   - Before invoking `codebuddy`, list the **exact files** DeepSeek owns for that task and do not edit those files in Antigravity until `codebuddy` exits and you have reviewed its diff.
4. **USER ACCEPTANCE BEFORE COMMITTING**:
   - Do **NOT** auto-commit after completing a batch. Present verification results and ask the user to inspect/accept first; only `git commit` after explicit user approval.
5. **CLEAN GIT CHECKPOINT BEFORE & AFTER**:
   - Verify `git status` before dispatching a task so DeepSeek's diff stays cleanly reviewable.
   - Never touch `TODO-only-for-user-read.md` (excluded via `.git/info/exclude`), `third_party/`, `runs/`, `assets/`, or `data/` unless explicitly asked.

## Standard Invocation Shape

Run from the repository root (`D:\Personal\0-Project\akafox`):

```powershell
codebuddy -p --model deepseek-v4.1-flash --permission-mode acceptEdits --max-turns 35 --output-format json "<TASK_PROMPT>"
```

- **Keep tasks small & scoped**: Keep each DeepSeek prompt under ~200 lines of changes, never tell it to inspect `third_party/`, and never use `--tools` to strip `Bash` (leaving `Bash` in toolset with `acceptEdits` cleanly auto-denies shell instead of triggering `skipRun` stalls).
- Pass a `NotificationTimeoutSeconds` when running via `run_command`.
- Always include in `<TASK_PROMPT>`:
  1. **Context & Exact Goal**: Root cause or feature behavior agreed with the user.
  2. **Writable Files**: Explicit list of files DeepSeek is allowed to modify/create.
  3. **Out-of-Scope / Do-Not-Touch**: Explicit boundaries (e.g., do not edit Rust patch, do not alter unrelated modules).
  4. **Verification Command(s)** DeepSeek should run before finishing (e.g., `npm run build` in `web/`, `D:\Miniconda\Miniconda\envs\a1\python.exe tests\test_playground.py`).

## Mandatory Review Checklist After DeepSeek Finishes

1. Inspect `git status -s` and `git diff` across every touched file—confirm no unintended files were modified and no subtle regressions were introduced.
2. Re-run builds & tests directly from Antigravity:
   - Frontend: `Push-Location web; npm run build; Pop-Location` (updates `src/akafox/playground/static/`).
   - Backend: `D:\Miniconda\Miniconda\envs\a1\python.exe tests\test_interactive_parity.py` and `tests\test_playground.py`.
3. Only report checks as passing if you ran them after the final edit and observed zero failures.
