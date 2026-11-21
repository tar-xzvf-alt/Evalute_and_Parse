"""Independent arithmetic and artifact checks for a completed Louvain pilot."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.louvain_analysis import sha_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output
    import networkx as nx
    import numpy as np
    from scipy import sparse
    protocol = json.loads((out / "protocol.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    checks = Counter()

    def check(value, kind):
        if not value:
            raise AssertionError(kind)
        checks[kind] += 1

    def rows(name):
        return [json.loads(line) for line in (out / name).open()]

    artifact_hashes = json.loads((out / "artifact_hashes.json").read_text())
    for name, checksum in artifact_hashes.items():
        check(sha_file(out / name) == checksum, "artifact_sha256")
    for name, checksum in protocol["input_sha256"].items():
        check(sha_file(Path(name)) == checksum, "original_input_sha256")
    input_path = next(Path(p) for p in protocol["input_sha256"] if p.endswith("/inputs.jsonl"))
    pilot = input_path.parent
    predictions = {r["id"]: r for r in (
        json.loads(line) for line in (pilot / "inference_v1/B_predictions.jsonl").open())}
    source = {}
    for line in input_path.open():
        row = json.loads(line)
        if row["id"] in predictions:
            source[row["id"]] = {**row, **predictions[row["id"]]}
    check(len(source) == summary["included_rows"], "included_count")

    # Independent set intersections, not the generating counter implementation.
    topic_membership = rows("topic_family_membership.jsonl")
    family_ids = set()
    for family in topic_membership:
        family_ids.update(family["member_ids"])
        expected = min(
            (source[i] for i in family["member_ids"]),
            key=lambda r: (r["date"], r["post_id"], r["group_id"]),
        )
        check(expected["id"] == family["representative_id"], "earliest_representative")
    check(family_ids == set(source), "family_coverage")
    check(sum(r["members"] for r in topic_membership) == len(source), "family_disjoint")
    for name, ids in [
        ("pilot_units", set(source)),
        ("family_representatives", {f["representative_id"] for f in topic_membership}),
    ]:
        sets = {t: {i for i in ids if t in source[i]["topics"]} for t in range(1, 9)}
        graph = nx.read_graphml(out / f"topics_{name}.graphml", node_type=int)
        info = summary["topics"][name]
        for t in sets:
            check(len(sets[t]) == info["topic_frequencies"].get(str(t), 0), "topic_frequency")
        for a, b in itertools.combinations(sets, 2):
            joint = len(sets[a] & sets[b])
            check(joint == info["joint_counts"].get(f"{a}:{b}", 0), "topic_joint")
            if joint:
                check(abs(graph[a][b]["weight"] - joint / len(sets[a] | sets[b])) < 1e-12,
                      "jaccard")
            else:
                check(not graph.has_edge(a, b), "zero_edge_absent")
        groups = [set(g) for g in info["groups"]]
        total = graph.size(weight="weight")
        degree = dict(graph.degree(weight="weight"))
        independent_modularity = sum(
            sum(d["weight"] for a, b, d in graph.edges(data=True) if a in g and b in g) / total
            - (sum(degree[n] for n in g) / (2 * total)) ** 2
            for g in groups
        ) if total else None
        check(abs(independent_modularity - info["modularity"]) < 1e-12, "topic_modularity")

    nodes, assignments = rows("housing_nodes.jsonl"), rows("housing_assignments.jsonl")
    matrix = sparse.load_npz(out / "housing_tfidf.npz")
    neighbors = np.load(out / "housing_neighbors.npz")
    graph = nx.read_graphml(out / "housing.graphml", node_type=int)
    check(len(nodes) == matrix.shape[0] == len(assignments) == len(graph), "housing_coverage")
    check([r["node"] for r in nodes] == list(range(len(nodes))), "node_order")
    check(np.allclose(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel(), 1., atol=1e-5),
          "tfidf_l2_norm")
    expected_edges = {}
    for i, (ds, js) in enumerate(zip(neighbors["distances"], neighbors["indices"])):
        candidates = [(float(d), int(j)) for d, j in zip(ds, js) if int(j) != i][:20]
        for distance, j in candidates:
            cosine = max(0., min(1., 1 - distance))
            if cosine >= .15 and cosine > 0:
                key = tuple(sorted((i, j)))
                expected_edges[key] = max(expected_edges.get(key, 0), cosine)
    check(len(expected_edges) == graph.number_of_edges(), "knn_edge_count")
    for (a, b), weight in expected_edges.items():
        check(graph.has_edge(a, b) and abs(graph[a][b]["weight"] - weight) < 1e-7,
              "knn_edge_weight")
    edges = list(expected_edges)
    for start in range(0, len(edges), 2048):
        chunk = edges[start:start + 2048]
        aa, bb = zip(*chunk)
        actual = np.asarray(matrix[list(aa)].multiply(matrix[list(bb)]).sum(axis=1)).ravel()
        check(np.allclose(actual, [expected_edges[e] for e in chunk], atol=2e-5),
              "independent_cosine_chunk")
    counts = Counter(a["community"] for a in assignments)
    groups = {}
    for row in assignments:
        check(row["id"] == nodes[row["node"]]["id"], "assignment_identity")
        groups.setdefault(row["community"], set()).add(row["node"])
    check(sum(counts.values()) == len(nodes), "partition_exhaustive")
    community_info = json.loads((out / "housing_communities.json").read_text())
    for community in community_info:
        group = groups[community["community"]]
        check(len(group) == community["size"], "community_size")
        actual = Counter(source[nodes[n]["id"]]["assessment"] for n in group)
        check(dict(actual) == community["assessment_counts"], "assessment_counts")
        check(nx.is_connected(graph.subgraph(group)) == community["connected"], "community_connectivity")
        for example in community["examples"]:
            check(example["text"] == source[example["id"]]["text"], "original_example_text")
            check(example["id"] in {nodes[n]["id"] for n in group}, "example_membership")
    m = graph.size(weight="weight")
    degrees = dict(graph.degree(weight="weight"))
    internal = Counter()
    node_groups = {n: c for c, g in groups.items() for n in g}
    for a, b, data in graph.edges(data=True):
        if node_groups[a] == node_groups[b]:
            internal[node_groups[a]] += data["weight"]
    q = sum(internal[c] / m - (sum(degrees[n] for n in g) / (2 * m)) ** 2
            for c, g in groups.items())
    check(abs(q - summary["housing"]["primary"]["modularity"]) < 1e-10, "housing_modularity")
    check(len(json.loads((out / "housing_stability.json").read_text())) == 27, "housing_runs")
    check(sum(len(r["runs"]) for r in json.loads((out / "topic_stability.json").read_text())) == 18,
          "topic_runs")
    result = {"status": "passed", "checks": dict(checks), "total_checks": sum(checks.values()),
              "input_artifacts_unchanged": True, "new_api_requests": 0}
    save_path = out / "independent_verification.json"
    with save_path.open("x") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
