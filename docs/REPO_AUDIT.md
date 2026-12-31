# Audit of github.com/ImprintLab/Medical-Graph-RAG (branch main)

Method: a read-only web agent fetched the README and run.py, retrieve.py, creat_graph.py, utils.py,
summerize.py, data_chunk.py. NOT read: nano_graphrag/, camel/, agentic_chunker.py, the LICENSE text, the
issue threads, and the paper. Statements below are limited to the files read. Re-check before quoting in the report.

## Findings
- Licence: MIT (repo sidebar + LICENSE file present; text not opened).
- Entry point `run.py`: `-construct_graph` builds the graph, `-inference` answers a query.
- **Retrieval is an LLM scan, not embedding search.** `retrieve.py: seq_ret` runs
  `MATCH (s:Summary) RETURN s.content, s.gid` and then calls the LLM once per Summary node to rate its
  similarity to the question ("very similar" ... "totally not similar"), then takes the best gid.
  Cost per query = Q (question chunks) + **N** (stored Summary nodes) + 2 (final answer calls). N grows with every
  ingested document. Only the first chunk of each summary is compared.
- Embeddings are used only at construction (node merge / linking), not at query time.
- **No tag hierarchy found:** the words tag, cluster, top-down, bottom-up, refine, U-Retrieval do not appear in the
  code read. The only tree-like thing is a flat Summary -> node link. Open issue #26 asks about "Hierarchical
  Clustering and U-Retrieval" (title only; thread not read).
- Dependencies: hard-coded `gpt-4-1106-preview` + `text-embedding-3-small` (OpenAI, paid), Neo4j with APOC and GDS plugins,
  MIMIC-IV data; README says UMLS needs an approved account. None of this fits a zero-budget, no-Docker project.
- Possible README/code gap on `-trinity`: `ref_link` (creates cross-graph REFERENCE edges) was not called in the
  files read. Observation only, not a confirmed bug.

## What this means for our project
- Our pitch holds: "faithful tag-tree retrieval" fills a gap (no tag hierarchy in the public code), and the repo's
  per-summary LLM scan is the flat-scan baseline of C3.
- Flat-scan cost model for C3: calls/query = Q + N + 2. In our pool N = 1100 (one summary per abstract), so
  about 1100+ calls per query. We will report this analytically, because 100 queries x 1100 calls is impossible on a
  500-requests-a-day free tier. A small measured run (a few queries over a small pool) can confirm the formula.
