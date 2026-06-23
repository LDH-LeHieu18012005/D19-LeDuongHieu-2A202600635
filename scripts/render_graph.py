"""Render the persisted NetworkX graph as a PNG deliverable."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graphrag.graphrag import DATA_PROCESSED, load_graph


def short_label(value: object, length: int = 26) -> str:
    text = str(value).replace("\n", " ")
    return text if len(text) <= length else f"{text[: length - 1]}…"


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a GraphRAG knowledge graph to PNG.")
    parser.add_argument(
        "--input", type=Path, default=DATA_PROCESSED / "knowledge_graph.json", help="Saved graph JSON."
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports") / "knowledge_graph_pilot.png", help="PNG output path."
    )
    parser.add_argument(
        "--max-edges", type=int, default=20, help="Maximum relations shown in the readable PNG preview."
    )
    args = parser.parse_args()

    graph = load_graph(args.input)
    if not graph.nodes:
        raise ValueError("The graph is empty; index chunks before rendering it.")

    # The full MultiDiGraph remains the query source of truth. The PNG is a
    # readable preview: rendering every label in a large corpus creates an
    # illegible cloud rather than a useful submission screenshot.
    selected_edges = list(graph.edges(keys=True, data=True))[: args.max_edges]
    view = nx.DiGraph()
    for source, target, _, data in selected_edges:
        view.add_edge(source, target, relation=data.get("relation", "RELATED_TO"))
    positions = nx.spring_layout(view, seed=19, k=1.15 / max(len(view), 1) ** 0.5)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(16, 11))
    nx.draw_networkx_edges(view, positions, ax=axis, edge_color="#94a3b8", alpha=0.55, width=0.9)
    nx.draw_networkx_nodes(
        view,
        positions,
        ax=axis,
        node_size=[420 + 90 * view.degree(node) for node in view.nodes],
        node_color="#2563eb",
        alpha=0.88,
        linewidths=0.7,
        edgecolors="white",
    )
    nx.draw_networkx_labels(view, positions, labels={node: short_label(node) for node in view.nodes}, font_size=7.5, ax=axis)
    nx.draw_networkx_edge_labels(
        view,
        positions,
        edge_labels={(source, target): short_label(data["relation"], 18) for source, target, data in view.edges(data=True)},
        font_size=6,
        rotate=False,
        ax=axis,
    )
    axis.set_title(
        f"GraphRAG knowledge-graph preview — {len(selected_edges)} of {graph.number_of_edges()} relations",
        fontsize=15,
        pad=18,
    )
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(args.output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved graph visualization: {args.output}")


if __name__ == "__main__":
    main()
