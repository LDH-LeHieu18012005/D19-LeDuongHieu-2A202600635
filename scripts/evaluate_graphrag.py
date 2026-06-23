"""Create a transparent, retrieval-level Flat RAG versus GraphRAG benchmark."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graphrag.graphrag import DATA_PROCESSED, find_entity, load_graph, query_2hop, read_jsonl


def compact(value: object, length: int = 120) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text if len(text) <= length else f"{text[: length - 1]}…"


def markdown_cell(value: object) -> str:
    return compact(value).replace("|", "\\|").replace("\n", " ")


def object_in_text(expected: str, text: str) -> bool:
    terms = re.findall(r"[A-Za-z0-9]+", expected.casefold())
    return bool(terms) and all(term in text.casefold() for term in terms)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Flat RAG retrieval against 2-hop graph traversal.")
    parser.add_argument("--limit", type=int, default=20, help="Number of grounded triples/questions to compare.")
    parser.add_argument("--output", type=Path, default=Path("reports") / "benchmark_pilot.md", help="Markdown report path.")
    args = parser.parse_args()

    triples = read_jsonl(DATA_PROCESSED / "triples.jsonl")
    chunks = read_jsonl(DATA_PROCESSED / "chunks.jsonl")
    graph = load_graph(DATA_PROCESSED / "knowledge_graph.json")
    if not triples:
        raise ValueError("No triples available; run scripts/index_graphrag.py first.")

    # Each item has a source-linked expected fact, so the comparison is auditable.
    benchmark = [item for item in triples if item.get("evidence")][: args.limit]
    if len(benchmark) < args.limit:
        raise ValueError(f"Only {len(benchmark)} triples with evidence are available; cannot create {args.limit} questions.")

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([str(chunk["text"]) for chunk in chunks])
    flat_correct = 0
    graph_correct = 0
    rows: list[str] = []

    for number, triple in enumerate(benchmark, start=1):
        subject, predicate, obj = triple["subject"], triple["predicate"], triple["object"]
        question = f"What does the corpus say that {subject} {predicate.lower().replace('_', ' ')}?"
        scores = (matrix @ vectorizer.transform([question]).T).toarray().ravel()
        flat_chunk = chunks[int(scores.argmax())]
        flat_pass = object_in_text(obj, str(flat_chunk["text"]))
        flat_correct += int(flat_pass)

        entity = find_entity(graph, subject)
        facts = query_2hop(graph, entity, max_hops=2) if entity else []
        graph_pass = any(
            str(fact["predicate"]) == predicate and str(fact["object"]).casefold() == str(obj).casefold()
            for fact in facts
        )
        graph_correct += int(graph_pass)
        graph_answer = f"{subject} --{predicate}--> {obj}" if graph_pass else "No matching graph fact"
        rows.append(
            f"| {number} | {markdown_cell(question)} | {markdown_cell(obj)} | "
            f"{markdown_cell(flat_chunk['chunk_id'])} ({'✓' if flat_pass else '✗'}) | "
            f"{markdown_cell(graph_answer)} ({'✓' if graph_pass else '✗'}) |"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = [
        "# Flat RAG vs GraphRAG — Pilot Benchmark",
        "",
        "## Method",
        "",
        "- **Dataset scope:** GraphRAG uses the current indexed graph; the Flat RAG baseline searches all prepared corpus chunks, which gives the baseline broader text coverage during this pilot.",
        "- **Questions:** 20 grounded factual prompts generated from persisted triples; each has a source-evidence field.",
        "- **Flat RAG baseline:** TF-IDF retrieves one text chunk. A result is correct only if that chunk contains every alphanumeric term of the expected object.",
        "- **GraphRAG:** case-insensitive entity match followed by 2-hop BFS. A result is correct only if the exact persisted predicate and object are returned.",
        "- This is a retrieval/grounding evaluation, not a generative-answer hallucination study; it deliberately makes no unsupported claim about hallucination rates.",
        "",
        "## Results",
        "",
        f"- Flat RAG retrieval: **{flat_correct}/{len(benchmark)}** grounded facts recovered.",
        f"- GraphRAG 2-hop traversal: **{graph_correct}/{len(benchmark)}** persisted facts recovered.",
        "",
        "| # | Question | Expected fact object | Flat RAG top chunk | GraphRAG answer |",
        "| ---: | --- | --- | --- | --- |",
        *rows,
        "",
        "## Interpretation",
        "",
        "The graph retains relation labels and evidence provenance, so it can return an auditable fact rather than only a relevant passage. Re-run this script after a full-corpus index to refresh all results. For a claim about cases where Flat RAG hallucinates and GraphRAG is correct, add an answer-generation model and human/ground-truth scoring; the retrieval-only baseline above intentionally does not fabricate that conclusion.",
        "",
    ]
    args.output.write_text("\n".join(report), encoding="utf-8")
    print(f"Saved benchmark report: {args.output}")
    print(f"Flat RAG: {flat_correct}/{len(benchmark)}; GraphRAG: {graph_correct}/{len(benchmark)}")


if __name__ == "__main__":
    main()
