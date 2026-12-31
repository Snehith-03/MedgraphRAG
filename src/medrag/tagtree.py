"""Tag hierarchy + top-down retrieval (our version of MedGraphRAG's tag tree and U-Retrieval, top-down half).

Paper recipe (Sec. 2.2): each unit gets tags; units are grouped by agglomerative clustering on tag
similarity. Each round computes a dynamic threshold delta_t that lets the top 20% most similar pairs
merge, and two groups merge only if ALL pairwise similarities between their members exceed delta_t.
At most 12 layers. Retrieval starts at the top layer and repeatedly picks the most similar node.

Departures (logged in docs/DECISIONS.md): unit = one abstract; tags = MeSH terms (not LLM categories);
merged tag-summary = most frequent member tags (no LLM call); query is embedded directly (no LLM tags).
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

# MeSH "check tags" describe the study population, not the topic. They would dominate similarity.
CHECK_TAGS = {
    "Humans", "Animals", "Male", "Female", "Adult", "Aged", "Aged, 80 and over", "Middle Aged",
    "Adolescent", "Child", "Child, Preschool", "Infant", "Infant, Newborn", "Young Adult",
    "Pregnancy", "Retrospective Studies", "Prospective Studies", "Follow-Up Studies",
    "Cross-Sectional Studies", "Cohort Studies", "Case-Control Studies", "Treatment Outcome",
    "Risk Factors", "Time Factors", "Surveys and Questionnaires", "Incidence", "Prevalence",
    "Reproducibility of Results", "Sensitivity and Specificity", "Retrospective Studies",
}


@dataclass
class Node:
    id: int
    layer: int
    members: list          # leaf (abstract) indices under this node
    children: list         # child node ids ([] for leaves)
    tags: Counter = field(default_factory=Counter)
    vec_sum: np.ndarray = None   # sum of unit tag vectors (multiset over members)
    n_tags: int = 0
    summary: str = ""            # the node's "tag-summary" text
    summary_vec: np.ndarray = None

    def mean(self):
        return self.vec_sum / self.n_tags if self.n_tags else self.vec_sum


def clean_tags(tags):
    kept = [t for t in tags if t not in CHECK_TAGS]
    return kept if kept else list(tags)  # fall back if an abstract has only check tags


class TagTree:
    def __init__(self, nodes, layers):
        self.nodes = nodes      # id -> Node
        self.layers = layers    # layers[0] = leaf ids ... layers[-1] = top layer ids

    # ---- top-down retrieval ----
    def descend(self, qvec, target_size=10, score=None):
        """Greedy top-down search (as in the paper: argmax similarity at each layer).
        score(node) -> float decides how a node is compared with the query; default compares the
        query vector with the node's tag-summary embedding.
        Returns (node, path, n_scored). Stops at a node with <= target_size abstracts."""
        score = score or (lambda node: qvec @ node.summary_vec)
        cur = self.layers[-1]
        path, scored = [], 0
        while True:
            sims = np.array([score(self.nodes[i]) for i in cur])
            scored += len(cur)
            best = self.nodes[cur[int(sims.argmax())]]
            path.append(best.id)
            if len(best.members) <= target_size or not best.children:
                return best, path, scored
            cur = best.children

    def search(self, score, target_size=10, beam=1):
        """Beam version of the descent. beam=1 is exactly the paper's greedy argmax.
        Keeps the best `beam` nodes per layer; returns (final nodes, n_scored)."""
        frontier, final, scored = list(self.layers[-1]), [], 0
        while frontier:
            sims = np.array([score(self.nodes[i]) for i in frontier])
            scored += len(frontier)
            keep = [frontier[j] for j in np.argsort(-sims)[:beam]]
            frontier = []
            for i in keep:
                node = self.nodes[i]
                if len(node.members) <= target_size or not node.children:
                    final.append(node)
                else:
                    frontier.extend(node.children)
        return final, scored

    def layer_sizes(self):
        return [len(l) for l in self.layers]


def build_tree(tags_per_doc, tag_vec, max_layers=12, top_frac=0.2, linkage="complete"):
    """tags_per_doc: list[list[str]]; tag_vec: dict tag -> unit vector. Returns a TagTree.
    linkage='complete' = the paper's rule (all member pairs must exceed delta);
    linkage='average'  = departure: group similarity is the mean over member pairs (no all-pairs check)."""
    dim = len(next(iter(tag_vec.values())))
    nodes = {}
    for i, raw in enumerate(tags_per_doc):
        tags = clean_tags(raw)
        vs = np.zeros(dim) if not tags else np.sum([tag_vec[t] for t in tags], axis=0)
        nodes[i] = Node(id=i, layer=0, members=[i], children=[], tags=Counter(tags),
                        vec_sum=vs, n_tags=len(tags))
    n = len(nodes)
    leaf_mean = np.stack([nodes[i].mean() for i in range(n)])
    leaf_sim = leaf_mean @ leaf_mean.T   # mean pairwise tag cosine between two abstracts

    current = list(range(n))
    layers = [current[:]]
    next_id = n
    for layer in range(1, max_layers + 1):
        m = len(current)
        if m <= 1:
            break
        means = np.stack([nodes[i].mean() for i in current])
        sim = means @ means.T
        iu = np.triu_indices(m, 1)
        vals = sim[iu]
        delta = np.quantile(vals, 1 - top_frac)            # dynamic threshold: top 20% of pairs
        merged, new_ids = set(), []
        for idx in np.argsort(-vals):
            if vals[idx] < delta or len(merged) >= m - 1:
                break
            a, b = current[iu[0][idx]], current[iu[1][idx]]
            if a in merged or b in merged:
                continue
            # paper's rule: every member pair across the two groups must exceed delta
            if linkage == "complete" and leaf_sim[np.ix_(nodes[a].members, nodes[b].members)].min() < delta:
                continue
            na, nb = nodes[a], nodes[b]
            nodes[next_id] = Node(
                id=next_id, layer=layer, members=na.members + nb.members, children=[a, b],
                tags=na.tags + nb.tags, vec_sum=na.vec_sum + nb.vec_sum, n_tags=na.n_tags + nb.n_tags)
            merged |= {a, b}
            new_ids.append(next_id)
            next_id += 1
        if not new_ids:
            break  # nothing satisfies the all-pairs rule: stop, current layer becomes the top
        current = [i for i in current if i not in merged] + new_ids
        layers.append(current[:])
    return TagTree(nodes, layers)


def add_summaries(tree: TagTree, embedder, top_tags=8):
    """Tag-summary of a node = its most frequent tags (ties: alphabetical), embedded as one string."""
    ids = list(tree.nodes)
    for i in ids:
        node = tree.nodes[i]
        common = sorted(node.tags.items(), key=lambda kv: (-kv[1], kv[0]))[:top_tags]
        node.summary = "; ".join(t for t, _ in common)
    vecs = embedder.encode([tree.nodes[i].summary for i in ids])
    for i, v in zip(ids, vecs):
        tree.nodes[i].summary_vec = v
