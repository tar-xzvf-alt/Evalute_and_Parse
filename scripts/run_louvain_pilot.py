"""Run both Louvain pilots on frozen local inputs; never calls VK, LLM or BERT."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import html
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import sys

# Keep collection responsive and prevent BLAS thread oversubscription.
for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.louvain_analysis import (
    TOPICS, ASSESSMENTS, STOP_WORDS, clean_text, collapse_families,
    labels_for, neighbor_graph, partition, partition_stats,
    sha_file, summarize_communities, topic_graph, validate_prediction,
)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_rows(pilot):
    with (pilot / "inference_v1/status.json").open() as stream:
        status = json.load(stream)
    if status["status"] != "completed":
        raise ValueError("Inference is not completed")
    predictions = {}
    for line in (pilot / "inference_v1/B_predictions.jsonl").open():
        row = json.loads(line)
        validate_prediction(row)
        if row["id"] in predictions:
            raise ValueError("Duplicate B ID")
        predictions[row["id"]] = row
    included, a_ids = set(), set()
    for line in (pilot / "inference_v1/A_predictions.jsonl").open():
        row = json.loads(line)
        if row["id"] in a_ids:
            raise ValueError("Duplicate A ID")
        a_ids.add(row["id"])
        if row["include"]:
            included.add(row["id"])
    if included != set(predictions):
        raise ValueError("A inclusion and B coverage differ")
    rows, all_ids = [], set()
    for line in (pilot / "inputs.jsonl").open():
        row = json.loads(line)
        if row["id"] in all_ids:
            raise ValueError("Duplicate input ID")
        all_ids.add(row["id"])
        if row["id"] != f"VK:{row['group_id']}:{row['post_id']}":
            raise ValueError("Identity mismatch")
        if row["id"] in predictions:
            rows.append({**row, **predictions[row["id"]]})
    if all_ids != a_ids or len(rows) != len(predictions):
        raise ValueError("Input coverage mismatch")
    if len(all_ids) != status["rows"] or len(rows) != status["A_included"]:
        raise ValueError("Inference status mismatch")
    return sorted(rows, key=lambda r: r["id"]), len(all_ids)


def stability(graph, resolution, seeds, reference):
    from sklearn.metrics import adjusted_rand_score
    nodes = sorted(graph)
    base = labels_for(reference, nodes)
    records = []
    for seed in seeds:
        groups = partition(graph, resolution, seed)
        records.append({
            "seed": seed, "resolution": resolution,
            **partition_stats(graph, groups, resolution),
            "ari_vs_primary": adjusted_rand_score(base, labels_for(groups, nodes)),
            "groups": [sorted(g) for g in groups] if len(graph) == 8 else None,
        })
    return records


def topic_experiment(rows, out, protocol):
    import networkx as nx
    graphs, all_stability = {}, []
    unique, membership = collapse_families(rows)
    jsonl(out / "topic_family_membership.jsonl", membership)
    for name, subset in [("pilot_units", rows), ("family_representatives", unique)]:
        graph, freq, pairs = topic_graph(subset)
        primary = partition(graph)
        jsonl(out / f"topics_{name}_edges.jsonl", [
            {"a": a, "b": b, **data} for a, b, data in graph.edges(data=True)])
        nx.write_graphml(graph, out / f"topics_{name}.graphml")
        runs = []
        for resolution in protocol["resolutions"]:
            runs += stability(graph, resolution, protocol["seeds"], primary)
        all_stability.append({"population": name, "runs": runs})
        graphs[name] = {
            "rows": len(subset), "topic_frequencies": dict(freq),
            "no_topics": sum(not r["topics"] for r in subset),
            "multi_topic": sum(len(r["topics"]) > 1 for r in subset),
            "joint_counts": {f"{a}:{b}": count for (a, b), count in pairs.items()},
            "groups": [sorted(g) for g in primary], **partition_stats(graph, primary),
        }
    save(out / "topic_stability.json", all_stability)
    return graphs


def housing_experiment(rows, out, protocol):
    import networkx as nx
    import numpy as np
    from scipy import sparse
    from sklearn import config_context
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import adjusted_rand_score
    from sklearn.neighbors import NearestNeighbors
    candidates = [r for r in rows if 4 in r["topics"]]
    representatives, membership = collapse_families(candidates)
    jsonl(out / "housing_family_membership.jsonl", membership)
    cleaned = [clean_text(r["text"]) for r in representatives]
    eligible = [(r, text) for r, text in zip(representatives, cleaned) if text]
    excluded = [r["id"] for r, text in zip(representatives, cleaned) if not text]
    vectorizer = TfidfVectorizer(
        lowercase=False, token_pattern=r"(?u)\b[а-яё]{3,}\b",
        min_df=3, max_df=.85, max_features=30000, ngram_range=(1, 2),
        sublinear_tf=True, dtype=np.float32,
    )
    matrix = vectorizer.fit_transform([text for _, text in eligible])
    nonzero = np.asarray(matrix.getnnz(axis=1)).ravel() > 0
    excluded += [row["id"] for (row, _), keep in zip(eligible, nonzero) if not keep]
    used = [row for (row, _), keep in zip(eligible, nonzero) if keep]
    matrix = matrix[nonzero]
    if matrix.shape[0] < 3:
        raise ValueError("Too few usable texts")
    sparse.save_npz(out / "housing_tfidf.npz", matrix)
    terms = vectorizer.get_feature_names_out()
    save(out / "housing_vocabulary.json", terms.tolist())
    save(out / "housing_idf.json", vectorizer.idf_.tolist())
    jsonl(out / "housing_nodes.jsonl", [
        {"node": i, **{k: row[k] for k in [
            "id", "group_id", "post_id", "source_region", "year", "assessment"]}}
        for i, row in enumerate(used)])
    neighbors = min(21, len(used))
    print(f"Housing: {len(candidates)} units -> {len(used)} nodes; {matrix.shape[1]} features", flush=True)
    with config_context(working_memory=128):
        model = NearestNeighbors(n_neighbors=neighbors, metric="cosine", algorithm="brute", n_jobs=1)
        model.fit(matrix)
        distances, indices = model.kneighbors(matrix)
    np.savez_compressed(out / "housing_neighbors.npz", distances=distances, indices=indices)
    graph = neighbor_graph(distances, indices, 20, .15)
    primary = partition(graph)
    nx.write_graphml(graph, out / "housing.graphml")
    jsonl(out / "housing_edges.jsonl", [
        {"a": a, "b": b, "weight": d["weight"]} for a, b, d in graph.edges(data=True)])
    labs = labels_for(primary, list(range(len(used))))
    jsonl(out / "housing_assignments.jsonl", [
        {"node": i, "id": row["id"], "community": labs[i]} for i, row in enumerate(used)])
    summaries = summarize_communities(matrix, terms, graph, primary, used)
    save(out / "housing_communities.json", summaries)
    settings = [(10, .15), (20, .15), (20, .25)]
    runs = []
    for k, threshold in settings:
        current = graph if (k, threshold) == (20, .15) else neighbor_graph(distances, indices, k, threshold)
        for resolution in protocol["resolutions"]:
            records = stability(current, resolution, protocol["seeds"], primary)
            for record in records:
                record.update(k=k, minimum_cosine=threshold)
            runs += records
        print(f"Checked graph: k={k}, cosine>={threshold}", flush=True)
    save(out / "housing_stability.json", runs)
    return {
        "candidate_units": len(candidates), "families": len(representatives),
        "excluded_zero_vector_ids": excluded, "tfidf_features": matrix.shape[1],
        "tfidf_nonzeros": matrix.nnz, "primary": partition_stats(graph, primary),
        "largest_communities": summaries[:15],
        "same_graph_seed_ari_min": min(r["ari_vs_primary"] for r in runs
                                     if r["k"] == 20 and r["minimum_cosine"] == .15
                                     and r["resolution"] == 1.),
        "all_settings_ari_range": [min(r["ari_vs_primary"] for r in runs),
                                   max(r["ari_vs_primary"] for r in runs)],
    }


def draw_results(out, topics, housing):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    graph = nx.read_graphml(out / "topics_pilot_units.graphml", node_type=int)
    groups = topics["pilot_units"]["groups"]
    lookup = {n: i for i, group in enumerate(groups) for n in group}
    labels = {n: f"{n}. {TOPICS[n]}" for n in graph}
    labels[5] = "5. Транспорт /\nгородская среда"
    labels[6] = "6. Медицина /\nобразование / поддержка"
    fig, ax = plt.subplots(figsize=(13, 9))
    pos = nx.spring_layout(graph, seed=17, weight="weight", k=1.3)
    nx.draw_networkx_edges(graph, pos, ax=ax, width=[
        .5 + 18 * d["weight"] for _, _, d in graph.edges(data=True)], alpha=.45, edge_color="#64748b")
    frequencies = topics["pilot_units"]["topic_frequencies"]
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=[
        700 + 2800 * frequencies[n] / max(frequencies.values()) for n in graph],
        node_color=[lookup[n] for n in graph], cmap=plt.get_cmap("Set2"))
    nx.draw_networkx_labels(graph, pos, labels, ax=ax, font_size=10, font_family="DejaVu Sans")
    ax.set_title("Связи восьми тем: вес ребра — Jaccard\nЦвет — Лувен, resolution=1; площадь — частота темы")
    ax.margins(.22)
    ax.axis("off")
    fig.tight_layout()
    for ext in ["svg", "png", "pdf"]:
        fig.savefig(out / f"topic_network.{ext}", dpi=160)
    plt.close(fig)
    # Avoid unreadable hairball: show only community sizes and composition.
    top = housing["largest_communities"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1.3, 1]})
    names = [f"C{r['community']}: " + ", ".join(r["keywords"][:3]) for r in top]
    axes[0].barh(names[::-1], [r["size"] for r in top][::-1], color="#3467ad")
    axes[0].set_xlabel("Представителей семейств")
    axes[0].set_title("Крупнейшие сообщества ЖКХ\nПодписи — ключевые выражения, не утверждённые подтемы")
    left = np.zeros(len(top))
    for assessment, color in zip(ASSESSMENTS, ["#54a68c", "#cf7070", "#b394d0", "#aab5c3"]):
        values = np.array([r["assessment_counts"].get(assessment, 0) / r["size"] for r in top][::-1])
        axes[1].barh([f"C{r['community']}" for r in top][::-1], values, left=left,
                     label=assessment, color=color)
        left += values
    axes[1].legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=2, fontsize=9)
    axes[1].set_xlabel("Доли исходных предсказаний оценки")
    fig.tight_layout()
    for ext in ["svg", "png", "pdf"]:
        fig.savefig(out / f"housing_communities.{ext}", dpi=160)
    plt.close(fig)


def report(out, summary):
    housing, topics = summary["housing"], summary["topics"]
    lines = [
        "# Лувен: два разведочных эксперимента", "",
        "Локальные сохранённые предсказания, без новых API/LLM/BERT, обучения и Росстат-корреляций.",
        "Это ограниченный пилот четырёх регионов 2020–2024 вне train-семейств, "
        "не весь ПФО и не независимый human-gold. Validation/test-семейства могут оставаться.", "",
        "## 1. ЖКХ: лексические сообщества",
        f"- Исходных единиц с темой 4: {housing['candidate_units']}.",
        f"- Семейств после объединения frozen near_group_id и точных текстов: {housing['families']}.",
        f"- Нулевых векторов исключено: {len(housing['excluded_zero_vector_ids'])}.",
        f"- Граф: {housing['primary']}.",
        f"- Минимальный ARI по seeds на основном графе: {housing['same_graph_seed_ari_min']:.4f}.",
        f"- Диапазон ARI по всем настройкам: {housing['all_settings_ari_range']}.", "",
        "Слова без лемматизации, URLs удалены; TF–IDF униграмм/биграмм, min_df=3, max_df=.85. "
        "Нет sentence embeddings. kNN union, k=20, cosine>=.15, resolution=1, seed=17. "
        "Изоляты сохраняются; не считаются содержательными подтемами. "
        "Названия ниже — автоматические ключевые выражения, не проверенная таксономия.", "",
    ]
    for community in housing["largest_communities"]:
        lines += [
            f"### C{community['community']}: {community['size']} текстов",
            ", ".join(community["keywords"]),
            f"Доля крупнейшего источника: {community['largest_source_share']:.1%}; "
            f"крупнейшего региона: {community['largest_region_share']:.1%}.",
            f"Оценки: {community['assessment_counts']}.",
        ]
        for example in community["examples"]:
            lines += [f"- `{example['id']}` ({example['source_region']}, {example['year']}): "
                      + example["text"][:900].replace("\n", " ")]
    lines += ["", "## 2. Восемь тем"]
    for name, record in topics.items():
        lines += [f"- {name}: {record['rows']} единиц; сообщества "
                  f"{record['groups']}; modularity={record['modularity']:.4f}; "
                  f"без тем={record['no_topics']}, несколько тем={record['multi_topic']}."]
    lines += [
        "", "Нормировка Jaccard: совместное число / число текстов хотя бы одной темы. "
        "Все восемь узлов сохраняются, положительные рёбра без порога, без петель. "
        "Сеть исходного пилота имеет source/year-dedup; глобальные семейства — отдельная "
        "чувствительность, сохраняется предсказание самого раннего представителя, не объединение меток.",
        "", "## Ограничения",
        "- Модулярность не является точностью, p-value или доказательством естественных подтем.",
        "- Лувен может возвращать несвязные сообщества; их число раскрыто.",
        "- Есть зависимость от графа, seeds и resolution; 27 запусков ЖКХ, по 9 для каждой сети тем.",
        "- Frozen семейства не гарантируют выявления всех пересказов; их объединение может быть неточным.",
        "- Оценки представителей семейств не являются годовыми равновесовыми региональными показателями.",
        "- Лексика/география/шаблоны редакции могут определять сообщества вместо проблем населения.",
        "- Метки модели не исправляются и не становятся человеческим эталоном.",
    ]
    text = "\n\n".join(lines) + "\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    # Dependency-free readable HTML, including full selected example text.
    blocks = ["<!doctype html><meta charset='utf-8'><title>Лувен: пилот</title>",
              "<style>body{font:17px sans-serif;max-width:1100px;margin:40px auto;line-height:1.5}"
              "pre{white-space:pre-wrap}img{max-width:100%}</style>",
              "<h1>Лувен: пилот</h1>",
              "<img src='topic_network.png'><img src='housing_communities.png'>",
              "<pre>" + html.escape(text) + "</pre>"]
    (out / "report.html").write_text("\n".join(blocks), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    out, pilot = args.output, args.pilot
    inputs = [
        pilot / "inputs.jsonl", pilot / "inference_v1/A_predictions.jsonl",
        pilot / "inference_v1/B_predictions.jsonl", pilot / "inference_v1/status.json",
        pilot / "frozen_pilot_protocol.json",
    ]
    before = {str(path.resolve()): sha_file(path) for path in inputs}
    import networkx
    import numpy
    import scipy
    import sklearn
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": [17, 29, 43], "resolutions": [.7, 1., 1.3],
        "primary": {"k": 20, "minimum_cosine": .15, "resolution": 1., "seed": 17},
        "graph_sensitivity": [[10, .15], [20, .15], [20, .25]],
        "frozen_before_results": True, "input_sha256": before,
        "python": platform.python_version(),
        "packages": {m.__name__: m.__version__ for m in [networkx, numpy, scipy, sklearn]},
        "stop_words": sorted(STOP_WORDS),
        "family_rule": "union exact casefold/whitespace and frozen near_group_id",
        "representative_rule": "earliest UTC, lower post_id, lower group_id",
        "topics_use_inherited_source_year_units": True,
        "new_llm_calls": 0, "new_bert_inference": False, "training": False,
        "rosstat_associations": False,
    }
    save(out / "protocol.json", protocol)
    shutil.copyfile(__file__, out / "runner_snapshot.py")
    shutil.copyfile(ROOT / "src/louvain_analysis.py", out / "analysis_snapshot.py")
    try:
        rows, input_count = load_rows(pilot)
        topics = topic_experiment(rows, out, protocol)
        housing = housing_experiment(rows, out, protocol)
        if any(sha_file(Path(path)) != checksum for path, checksum in before.items()):
            raise ValueError("Input artifact changed")
        summary = {
            "status": "completed", "completed_utc": datetime.now(timezone.utc).isoformat(),
            "input_rows": input_count, "included_rows": len(rows),
            "regions": sorted({r["source_region"] for r in rows}),
            "years": sorted({r["year"] for r in rows}),
            "original_inputs_unchanged": True, "topics": topics, "housing": housing,
        }
        draw_results(out, topics, housing)
        report(out, summary)
        save(out / "summary.json", summary)
        save(out / "artifact_hashes.json", {
            path.name: sha_file(path) for path in sorted(out.iterdir()) if path.is_file()
        })
        print(json.dumps({k: summary[k] for k in [
            "status", "input_rows", "included_rows", "original_inputs_unchanged"]}, indent=2), flush=True)
    except Exception as error:
        save(out / "failure.json", {"error_type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    main()
