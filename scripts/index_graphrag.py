"""Call an LLM to extract triples, then persist a queryable knowledge graph."""

from pathlib import Path
import argparse
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graphrag.graphrag import (
    DATA_PROCESSED,
    build_graph_from_triples,
    extract_triples_with_openai,
    read_jsonl,
    save_graph,
)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    """Atomically replace a small status file so a crash leaves the last checkpoint intact."""
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _append_jsonl(path: Path, records: list[dict[str, str]]) -> None:
    if not records:
        return
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract GraphRAG triples from prepared chunks.")
    parser.add_argument("--model", default="gpt-4.1-nano", help="OpenAI model used for extraction.")
    parser.add_argument("--limit", type=int, help="Optional number of chunks for a small-cost trial.")
    parser.add_argument("--resume", action="store_true", help="Continue from the latest on-disk checkpoint.")
    args = parser.parse_args()

    chunks = read_jsonl(DATA_PROCESSED / "chunks.jsonl")
    if not chunks:
        raise ValueError("No chunks to index. Run `python scripts/prepare_corpus.py` first.")

    triples_path = DATA_PROCESSED / "triples.jsonl"
    summary_path = DATA_PROCESSED / "index_summary.json"
    checkpoint_path = DATA_PROCESSED / "index_checkpoint.json"
    triples: list[dict[str, str]] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    completed_chunk_ids: list[str] = []
    skipped_chunk_ids: list[str] = []
    prior_elapsed = 0.0

    if args.resume and triples_path.exists():
        triples = read_jsonl(triples_path)
        if checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if checkpoint.get("model") != args.model:
                raise ValueError("Checkpoint model differs from --model; start a fresh index or use the original model.")
            completed_chunk_ids = list(checkpoint.get("completed_chunk_ids", []))
            skipped_chunk_ids = list(checkpoint.get("skipped_chunk_ids", []))
            usage.update(checkpoint.get("usage", {}))
            prior_elapsed = float(checkpoint.get("elapsed_seconds", 0.0))
        elif summary_path.exists():
            # Older pilot runs have no checkpoint. Their output always covered
            # the first N chunks, so seed a safe resumable checkpoint from it.
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            indexed_chunks = int(summary.get("indexed_chunks", 0))
            completed_chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks[:indexed_chunks]]
            usage.update(summary.get("usage", {}))
            prior_elapsed = float(summary.get("elapsed_seconds", 0.0))
    else:
        triples_path.write_text("", encoding="utf-8")

    completed = set(completed_chunk_ids)
    pending_chunks = [chunk for chunk in chunks if str(chunk["chunk_id"]) not in completed]
    if args.limit is not None:
        pending_chunks = pending_chunks[: args.limit]
    if not pending_chunks:
        print("No pending chunks to index.")
        return

    started_at = time.perf_counter()

    def checkpoint(chunk: dict[str, object], chunk_triples: list[dict[str, str]], chunk_usage: dict[str, int]) -> None:
        nonlocal prior_elapsed
        _append_jsonl(triples_path, chunk_triples)
        triples.extend(chunk_triples)
        completed_chunk_ids.append(str(chunk["chunk_id"]))
        elapsed_seconds = round(prior_elapsed + time.perf_counter() - started_at, 3)
        payload: dict[str, object] = {
            "status": "in_progress",
            "model": args.model,
            "indexed_chunks": len(completed_chunk_ids),
            "total_chunks": len(chunks),
            "completed_chunk_ids": completed_chunk_ids,
            "skipped_chunk_ids": skipped_chunk_ids,
            "triples": len(triples),
            "usage": chunk_usage,
            "elapsed_seconds": elapsed_seconds,
        }
        _write_json(checkpoint_path, payload)
        _write_json(summary_path, {key: value for key, value in payload.items() if key != "completed_chunk_ids"})

    _, usage = extract_triples_with_openai(
        pending_chunks,
        model=args.model,
        on_chunk_complete=checkpoint,
        initial_usage=usage,
    )
    elapsed_seconds = round(prior_elapsed + time.perf_counter() - started_at, 3)
    graph = build_graph_from_triples(triples)
    graph_path = DATA_PROCESSED / "knowledge_graph.json"
    save_graph(graph, graph_path)
    summary = {
        "status": "complete" if len(completed_chunk_ids) == len(chunks) else "partial",
        "model": args.model,
        "indexed_chunks": len(completed_chunk_ids),
        "total_chunks": len(chunks),
        "triples": len(triples),
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "usage": usage,
        "elapsed_seconds": elapsed_seconds,
    }
    _write_json(summary_path, summary)
    if summary["status"] == "complete" and checkpoint_path.exists():
        checkpoint_path.unlink()
    print(json.dumps(summary, indent=2))
    print(f"Saved triples: {triples_path}")
    print(f"Saved graph: {graph_path}")


if __name__ == "__main__":
    main()
