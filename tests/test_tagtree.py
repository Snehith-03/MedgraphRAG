"""Unit tests with tiny synthetic data (no model, no network). Run: python -m unittest discover tests"""
import unittest

import numpy as np

from medrag.tagtree import CHECK_TAGS, build_tree, clean_tags


def unit(v):
    v = np.array(v, float)
    return v / np.linalg.norm(v)


# Two topics: heart tags point along x, lung tags along y.
TAG_VEC = {
    "Heart": unit([1, 0.1]), "Aorta": unit([1, 0.2]), "Arrhythmia": unit([1, 0.0]),
    "Lung": unit([0.1, 1]), "Asthma": unit([0.0, 1]), "Bronchi": unit([0.2, 1]),
}
DOCS = [["Heart", "Aorta"], ["Heart", "Arrhythmia"], ["Aorta", "Arrhythmia"],
        ["Lung", "Asthma"], ["Lung", "Bronchi"], ["Asthma", "Bronchi"]]


class TagTreeTests(unittest.TestCase):
    def test_check_tags_removed_but_fallback_kept(self):
        self.assertEqual(clean_tags(["Humans", "Heart"]), ["Heart"])
        self.assertEqual(clean_tags(["Humans", "Male"]), ["Humans", "Male"])  # only check tags: keep
        self.assertIn("Humans", CHECK_TAGS)

    def test_groups_never_mix_topics_while_merging(self):
        tree = build_tree(DOCS, TAG_VEC)
        heart, lung = {0, 1, 2}, {3, 4, 5}
        for node in tree.nodes.values():
            if len(node.members) > 1 and node.layer <= 2:
                m = set(node.members)
                self.assertTrue(m <= heart or m <= lung, f"mixed cluster {m}")

    def test_layers_shrink_and_members_cover_all_leaves(self):
        tree = build_tree(DOCS, TAG_VEC)
        sizes = tree.layer_sizes()
        self.assertEqual(sizes[0], 6)
        self.assertTrue(all(a >= b for a, b in zip(sizes, sizes[1:])))
        for layer in tree.layers:
            covered = sorted(i for nid in layer for i in tree.nodes[nid].members)
            self.assertEqual(covered, list(range(6)))  # every layer partitions all abstracts

    def test_descent_finds_right_topic(self):
        tree = build_tree(DOCS, TAG_VEC)
        for node in tree.nodes.values():
            node.summary_vec = node.mean() / (np.linalg.norm(node.mean()) + 1e-9)
        node, path, scored = tree.descend(unit([1, 0.05]), target_size=3)
        self.assertTrue(set(node.members) <= {0, 1, 2})
        node, _, _ = tree.descend(unit([0.05, 1]), target_size=3)
        self.assertTrue(set(node.members) <= {3, 4, 5})


if __name__ == "__main__":
    unittest.main()
