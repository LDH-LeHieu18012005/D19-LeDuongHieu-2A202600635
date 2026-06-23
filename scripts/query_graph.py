"""Explore the saved GraphRAG knowledge graph without a further LLM call."""

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graphrag.graphrag import DATA_PROCESSED, find_entity, load_graph, query_2hop, textualize_facts


def main() -> None:
    parser = argparse.ArgumentParser(description="Find an entity and show its graph context.")
    parser.add_argument("entity", help="Entity name or a distinctive part of it.")
    parser.add_argument("--hops", type=int, default=2, help="BFS depth (default: 2).")
    args = parser.parse_args()

    graph_path = DATA_PROCESSED / "knowledge_graph.json"
    graph = load_graph(graph_path)
    entity = find_entity(graph, args.entity)
    if not entity:
        raise ValueError(f"No graph entity matches: {args.entity}")
    facts = query_2hop(graph, entity, max_hops=args.hops)
    print(f"Matched entity: {entity}\n")
    print(textualize_facts(facts) or "No related facts found.")


if __name__ == "__main__":
    main()
