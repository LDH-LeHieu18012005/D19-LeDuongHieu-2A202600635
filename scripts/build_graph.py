"""Build a queryable graph from checkpointed triples without calling an LLM."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graphrag.graphrag import DATA_PROCESSED, build_graph_from_triples, read_jsonl, save_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a graph from existing triples.jsonl.")
    parser.add_argument("--triples", type=Path, default=DATA_PROCESSED / "triples.jsonl")
    parser.add_argument("--output", type=Path, default=DATA_PROCESSED / "knowledge_graph.json")
    args = parser.parse_args()

    triples = read_jsonl(args.triples)
    if not triples:
        raise ValueError("No triples found; index at least one chunk first.")
    graph = build_graph_from_triples(triples)
    save_graph(graph, args.output)

    summary_path = DATA_PROCESSED / "index_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.update({"triples": len(triples), "nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()})
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges to {args.output}")


if __name__ == "__main__":
    main()
