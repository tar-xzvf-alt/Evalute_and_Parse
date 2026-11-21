"""Exploratory graphs over frozen predictions, not model fitting or SDG inference."""
from collections import Counter, defaultdict
import hashlib
import math
import re

TOPICS = {
    1: "Труд", 2: "Доходы/цены", 3: "Предприятия", 4: "Жильё/ЖКХ",
    5: "Транспорт/городская среда", 6: "Медицина/образование/поддержка",
    7: "Экология", 8: "Прочее",
}
ASSESSMENTS = ("positive", "negative", "mixed", "unassessable")
# Explicit, versioned lightweight preprocessing; no downloaded NLP resources.
STOP_WORDS = frozenset("""
без более больше будет будто быть вам вас ваш ваша ваши ведь весь все всего
всей всем всеми всех всё где года году год города город да даже для его еще
ещё если есть эта эти это этот эту уже или ими им их как какая какие какой
когда кто куда либо лишь мне мной может можно моей мои мой нам нами нас наш
наша наши него нее неё ней нем нём нет них ничего она они оно опять очень
перед при про раз разве себе себя сейчас со так также такие такой там тем
теми тех того тоже той только том тому тот тут уже чего чей чем через что
чтобы эта этих этому этом эту этом этом этом этом было были была будем
будут быть этом этом сегодня завтра вчера сообщает сообщили сообщила
рассказал рассказали сообщают подробнее подробности читать читайте ссылка
новости новость источник фото видео подписаться подписывайтесь нашему
нашего нашей наших своем своём своей своих своего своим рублей тысяч
например именно каждого каждый которая которые который которую которых
которым котором необходимо нужно после потому поэтому пока затем всегда
почему сколько несколько стороны между против около вместе сам сама сами
публикация публикации комментарии комментариях официальный сайте сайт
""".split())


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_text(text):
    """Only Russian lexical words; preserve original text separately."""
    text = re.sub(r"https?://\S+|www\.\S+", " ", text.casefold())
    text = re.sub(r"\[(?:club|id|public)\d+\|([^\]]*)\]", r"\1", text)
    words = re.findall(r"[а-яё]{3,}", text.replace("ё", "е"))
    return " ".join(word for word in words if word not in STOP_WORDS)


def validate_prediction(row):
    if row["assessment"] not in ASSESSMENTS:
        raise ValueError("Invalid assessment")
    topics = row["topics"]
    if len(set(topics)) != len(topics) or any(type(t) is not int or t not in TOPICS for t in topics):
        raise ValueError("Invalid topic set")


def collapse_families(rows):
    """Union frozen near-family and exact-text keys; choose earliest UTC then ID."""
    parent = list(range(len(rows)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    keys = {}
    for i, row in enumerate(rows):
        exact = " ".join(row["text"].casefold().split())
        for key in [("exact", exact), ("near", row.get("near_group_id") or row["id"])]:
            if key in keys:
                parent[root(i)] = root(keys[key])
            else:
                keys[key] = i
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    ordered = sorted(
        (sorted(group, key=lambda r: (r["date"], r["post_id"], r["group_id"]))
         for group in groups.values()),
        key=lambda group: group[0]["id"],
    )
    representatives, membership = [], []
    for group in ordered:
        representative = group[0]
        representatives.append(representative)
        membership.append({
            "representative_id": representative["id"],
            "member_ids": [row["id"] for row in group],
            "members": len(group),
            "source_count": len({r["group_id"] for r in group}),
            "assessment_disagreement": len({r["assessment"] for r in group}) > 1,
            "topic_disagreement": len({tuple(sorted(r["topics"])) for r in group}) > 1,
        })
    return representatives, membership


def topic_graph(rows):
    """Weighted undirected Jaccard graph; all eight nodes, no self edges."""
    import networkx as nx
    frequencies = Counter()
    pairs = Counter()
    for row in rows:
        validate_prediction(row)
        topics = sorted(row["topics"])
        frequencies.update(topics)
        for i, a in enumerate(topics):
            for b in topics[i + 1:]:
                pairs[a, b] += 1
    graph = nx.Graph()
    graph.add_nodes_from(TOPICS)
    for (a, b), joint in sorted(pairs.items()):
        graph.add_edge(
            a, b, weight=joint / (frequencies[a] + frequencies[b] - joint), count=joint,
        )
    return graph, frequencies, pairs


def neighbor_graph(distances, indices, k, threshold):
    """Union of directed kNN selections, maximum positive cosine as edge weight."""
    import networkx as nx
    if len(distances) != len(indices) or k < 1 or not 0 <= threshold <= 1:
        raise ValueError("Invalid neighbor configuration")
    graph = nx.Graph()
    graph.add_nodes_from(range(len(indices)))
    for i, (ds, js) in enumerate(zip(distances, indices)):
        used = 0
        for distance, j in zip(ds, js):
            j = int(j)
            if j == i:
                continue
            used += 1
            weight = max(0., min(1., 1. - float(distance)))
            if weight > 0 and weight >= threshold:
                previous = graph.get_edge_data(i, j, {}).get("weight", 0.)
                graph.add_edge(i, j, weight=max(weight, previous))
            if used == k:
                break
    return graph


def partition(graph, resolution=1., seed=17):
    import networkx as nx
    if graph.number_of_edges() == 0:
        return [{n} for n in sorted(graph)]
    groups = nx.community.louvain_communities(
        graph, weight="weight", resolution=resolution, seed=seed,
    )
    return sorted(groups, key=lambda g: (-len(g), min(g)))


def labels_for(groups, nodes):
    lookup = {node: i for i, group in enumerate(groups) for node in group}
    if set(lookup) != set(nodes) or sum(map(len, groups)) != len(nodes):
        raise ValueError("Partition is not exhaustive and disjoint")
    return [lookup[node] for node in nodes]


def partition_stats(graph, groups, resolution=1.):
    import networkx as nx
    labels_for(groups, list(graph))
    return {
        "nodes": len(graph), "edges": graph.number_of_edges(),
        "isolates": nx.number_of_isolates(graph),
        "connected_components": nx.number_connected_components(graph),
        "communities": len(groups), "non_singleton_communities": sum(len(g) > 1 for g in groups),
        "largest_community": max(map(len, groups), default=0),
        "disconnected_communities": sum(
            not nx.is_connected(graph.subgraph(g)) for g in groups if len(g) > 1),
        "modularity": (nx.community.modularity(graph, groups, weight="weight", resolution=resolution)
                       if graph.number_of_edges() else None),
    }


def summarize_communities(matrix, terms, graph, groups, rows):
    import numpy as np
    result = []
    for number, group in enumerate(groups):
        idx = sorted(group)
        centroid = np.asarray(matrix[idx].mean(axis=0)).ravel()
        top = centroid.argsort()[::-1][:12]
        # Rows and centroid have L2-normalized TF-IDF representations; normalize
        # centroid only for representative ranking, not for graph construction.
        scores = np.asarray(matrix[idx] @ centroid).ravel()
        ranked = sorted(range(len(idx)), key=lambda i: (-float(scores[i]), rows[idx[i]]["id"]))
        subset = [rows[i] for i in idx]
        sources = Counter(r["group_id"] for r in subset)
        regions = Counter(r["source_region"] for r in subset)
        result.append({
            "community": number, "size": len(group),
            "connected": partition_stats(graph.subgraph(group), [group])["connected_components"] == 1,
            "keywords": [str(terms[i]) for i in top if centroid[i] > 0],
            "provisional_label": " / ".join(str(terms[i]) for i in top[:3]),
            "assessment_counts": dict(Counter(r["assessment"] for r in subset)),
            "source_counts": dict(sources), "region_counts": dict(regions),
            "year_counts": dict(Counter(r["year"] for r in subset)),
            "largest_source_share": max(sources.values()) / len(subset),
            "largest_region_share": max(regions.values()) / len(subset),
            "examples": [
                {**{k: rows[idx[i]][k] for k in [
                    "id", "group_id", "post_id", "source_region", "year", "assessment"]},
                 "text": rows[idx[i]]["text"]}
                for i in ranked[:3]
            ],
        })
    return result
