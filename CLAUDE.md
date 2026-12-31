# CLAUDE.md — project rules for Claude Code

## Project
Simplified, faithful re-implementation of MedGraphRAG (paper: D:\MajorProject\BASE_PAPER.pdf;
repo: github.com/ImprintLab/Medical-Graph-RAG, MIT). The public repo has no tag hierarchy and makes
one LLM call per stored summary. Pitch: **"Faithful tag-tree retrieval, cheap and checkable, using only free resources."**

## Roles
Claude acts as mentor, code reviewer and engineer for a final-year B.Tech major project.
- Teach as we build; the student must be able to explain every file.
- Work in small steps. Explain BEFORE coding. Wait for the student's approval between phases.
- Never fabricate results, citations or data. Verify dataset licences and API free-tier limits before relying on them.
- Keep everything simple. No speculative features.

## Approved scope
- Graph: NetworkX (no Neo4j, no Docker).
- C1: tag-tree U-Retrieval (embedding search down a tag hierarchy, not an LLM scan).
- C2: DROPPED (decision D010): too much data plumbing and licence checking for little research value. MeSH stays only as the free tags of the C1 tree. No UMLS / MIMIC.
- C3: evaluation harness: accuracy, LLM calls per query, latency. Compare standard RAG vs flat-scan graph retrieval vs tag-tree.
- C4: simple automated citation-support check.
- UI: stretch goal only.

## Constraints
- Solo student, 2 months, zero budget. HP Victus, i5-12450H, 15.7 GB RAM, RTX 3050 4 GB. Python 3.12.
- **C: is almost full (~0.1 GB free).** Everything lives on D:. Project, `.venv`, and caches
  (`caches/pip`, `caches/hf`, `caches/tmp`) are inside `d:\MedgraphRAG`.
- Every terminal session: `. .\scripts\env.ps1` (sets PIP_CACHE_DIR, HF_HOME, TEMP, activates venv).

## Layout
- `src/medrag/` package; `tests/`; `scripts/`; `data/` (git-ignored); `results/` (logged eval outputs); `docs/`.
- Docs to keep updated: `docs/DECISIONS.md`, `docs/EXPERIMENTS.md`.

## Conventions
- Log every experiment in docs/EXPERIMENTS.md with config, numbers, and the raw result file path.
- Published (tracked) files carry NO dates. `docs/PROGRESS.md` and `docs/LESSON_*.md` are personal notes: kept on disk, listed in `.git/info/exclude`, never committed or pushed.
- Record every design choice (and rejected alternatives) in docs/DECISIONS.md.
- Secrets only in `.env` (git-ignored); never commit keys.
- Git commits: run `git commit` from the repo dir (never `git -C`), keep stdout intact (no -q, no piping).
