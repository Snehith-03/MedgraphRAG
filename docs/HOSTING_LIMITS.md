# Free hosting options for a live backend

Read from each provider's own pages by research agents; figures are quoted from those pages, and "not stated" means the
page read did not say. Free tiers change, so recheck before relying on any row. The need: a Python backend that loads
PyTorch (CPU), a ~90 MB embedding model and a ~140 MB NLI model. The RAM this needs has NOT been measured yet (planned).

| Service | Free allowance (quoted) | Card? | RAM / CPU | Verdict |
|---|---|---|---|---|
| Hugging Face Spaces, CPU Basic | "2 vCPU", "16 GB", listed as FREE hardware; sleeps after "48 hours" of inactivity | not stated | 16 GB fits | The overview page says "Gradio and Docker Spaces run on compute and require a paid plan to create: PRO for personal accounts" (PRO is listed at "$9 /month"). Only Static Spaces are free, plus up to 2 Gradio Spaces on ZeroGPU for free accounts. So not free for this app. |
| Render, free web service | "0.1 CPU / 512 MB RAM"; spins down after 15 min idle | not stated as required | 512 MB | Too small. Terms: "Do not use them for production applications." |
| Koyeb | not read (pricing page returned 403) | unknown | unknown | Unassessed. |
| Fly.io | "$5 of usage every month" only after adding a card; 2 GB machine costs $13.39 per month | yes | 2 GB costs more than the allowance | No. |
| Railway, free plan | "$5/month" credit; "1 vCPU / 0.5 GB" per service; sleeps after 5-10 min | no | 0.5 GB | Too small. |
| PythonAnywhere, Beginner | one web app; "512MB" file storage; outbound HTTP(S) only to an allowlist | not stated | not stated | Disk too small for PyTorch plus models; outbound allowlist may block needed hosts. |
| Google Cloud Run | "2 million requests free per month", "180,000 vCPU-seconds", "360,000 GiB-seconds"; scales to zero | billing account required | set per service | Could fit; a 2 GiB instance uses the GiB-second allowance in about 50 hours per month (arithmetic, not from the page). Needs a card. |
| GitHub Pages | static files only; site "no larger than 1 GB"; "100 GB per month" soft bandwidth | no | n/a | Cannot run Python. Fine for the frontend or a replay page. Not for sites that are "primarily ... providing commercial software as a service". |

Conclusion: no host is confirmed to run the live backend for free without a paid plan or a card. A replay site on
GitHub Pages is confirmed possible. The choice made is in DECISIONS.md (D013).

## Measured RAM of ask() (scripts/measure_ram.py, tree-tuned, cache-only so no API calls, Windows)
| Stage | In RAM now (MB) | Peak (MB) | Private (MB) |
|---|---|---|---|
| after importing numpy and torch | 199 | 199 | 181 |
| after build (pool, embedder, embeddings, tree) | 519 | 519 | 869 |
| after first ask, citation check skipped | 526 | 526 | 877 |
| after first ask WITH the NLI citation check | 1233 | 1399 | 1679 |
| steady state after 3 more asks | 1236 | 1402 | 1681 |
Without the check the process stays at about 525 MB (private about 880 MB). The NLI model and its runtime add about 700 MB.
Limits of this number: one process, one request at a time; Windows (Linux will differ); the saved embedding matrix was
used, so the very first build that embeds 3,685 chunks was not measured; "private" counts committed memory and may
overstate what a host's limit counts.
Reading: 512 MB hosts (Render free, Railway free) cannot hold even the no-check version. A 1 GB machine is too small with
the check. About 2 GB is the practical minimum for the full app.
