import importlib.util
import unittest

from src.louvain_analysis import (
    clean_text, collapse_families, labels_for, neighbor_graph, partition,
    partition_stats, topic_graph, validate_prediction,
)


class PreparationTests(unittest.TestCase):
    def test_cleaning_removes_urls_not_original(self):
        text = "ВОДА https://site.ru/отопление [club123|ЖКХ] трубы 2020"
        self.assertEqual(clean_text(text), "вода жкх трубы")
        self.assertIn("https", text)

    def test_transitive_union_and_earliest_representative(self):
        rows = [
            {"id": "a", "text": "ОДИН текст", "near_group_id": "x", "date": 3,
             "post_id": 3, "group_id": 1, "assessment": "positive", "topics": [4]},
            {"id": "b", "text": "один  текст", "near_group_id": "y", "date": 2,
             "post_id": 2, "group_id": 2, "assessment": "negative", "topics": [4]},
            {"id": "c", "text": "другой", "near_group_id": "y", "date": 1,
             "post_id": 1, "group_id": 3, "assessment": "mixed", "topics": [5]},
        ]
        used, memberships = collapse_families(rows)
        self.assertEqual([r["id"] for r in used], ["c"])
        self.assertEqual(memberships[0]["members"], 3)
        self.assertTrue(memberships[0]["topic_disagreement"])
        self.assertTrue(memberships[0]["assessment_disagreement"])
        self.assertEqual(rows[0]["assessment"], "positive")

    def test_invalid_labels_fail(self):
        for topics in [[1, 1], [9], [True]]:
            with self.assertRaises(ValueError):
                validate_prediction({"assessment": "negative", "topics": topics})

    def test_partition_validation(self):
        with self.assertRaises(ValueError):
            labels_for([{0, 1}, {1, 2}], [0, 1, 2])


@unittest.skipUnless(importlib.util.find_spec("networkx"), "optional graph environment")
class GraphTests(unittest.TestCase):
    def test_jaccard_and_all_eight_nodes(self):
        rows = [{"assessment": "negative", "topics": t} for t in [[1, 2], [1], [2, 3], []]]
        graph, frequencies, pairs = topic_graph(rows)
        self.assertEqual(len(graph), 8)
        self.assertAlmostEqual(graph[1][2]["weight"], 1 / 3)
        self.assertEqual(pairs[1, 2], 1)
        self.assertEqual(frequencies[1], 2)
        self.assertFalse(list(__import__("networkx").selfloop_edges(graph)))

    def test_knn_union_max_and_isolates(self):
        graph = neighbor_graph(
            [[0., .1, .9], [.2, 0., .9], [0., 1., 1.]],
            [[0, 1, 2], [0, 1, 2], [2, 1, 0]], k=1, threshold=.5)
        self.assertAlmostEqual(graph[0][1]["weight"], .9)
        self.assertEqual(graph.number_of_edges(), 1)
        self.assertEqual(partition_stats(graph, partition(graph))["isolates"], 1)

    def test_edgeless_partition(self):
        import networkx as nx
        graph = nx.empty_graph(3)
        groups = partition(graph)
        self.assertEqual(groups, [{0}, {1}, {2}])
        self.assertIsNone(partition_stats(graph, groups)["modularity"])

    def test_weighted_blocks_and_reproducibility(self):
        import networkx as nx
        graph = nx.Graph()
        for a, b in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]:
            graph.add_edge(a, b, weight=1.)
        graph.add_edge(2, 3, weight=.001)
        groups = partition(graph)
        self.assertEqual({frozenset(g) for g in groups}, {frozenset([0, 1, 2]), frozenset([3, 4, 5])})
        self.assertEqual(groups, partition(graph))


if __name__ == "__main__":
    unittest.main()
