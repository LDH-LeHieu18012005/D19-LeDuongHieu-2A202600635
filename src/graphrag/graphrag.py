"""Core utilities for the Lab Day 19 GraphRAG pipeline.

The pipeline intentionally keeps the original corpus separate from derived
artifacts:

``data/raw/*.txt`` -> ``data/processed/chunks.jsonl`` -> LLM triples -> graph.
"""

from __future__ import annotations

import json
import os
import re
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import networkx as nx


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

TRIPLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "triples": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                    "object": {"type": "string"},
                    "evidence": {"type": "string"},
                },
                "required": ["subject", "predicate", "object", "evidence"],
            },
        }
    },
    "required": ["triples"],
}


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _metadata_value(text: str, field: str) -> str:
    match = re.search(rf"^{re.escape(field)}:\s*(.+)$", text, re.MULTILINE)
    return _clean_text(match.group(1)) if match else ""


def load_corpus(raw_dir: Path | str = DATA_RAW) -> list[dict[str, str]]:
    """Load every UTF-8 ``.txt`` file and preserve its useful metadata."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw corpus directory not found: {raw_path}")

    documents: list[dict[str, str]] = []
    for path in sorted(raw_path.glob("*.txt")):
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        content_marker = re.search(r"^Full Content:\s*$", raw_text, re.MULTILINE)
        content = raw_text[content_marker.end() :] if content_marker else raw_text
        documents.append(
            {
                "document_id": path.stem,
                "source_file": path.name,
                "query": _metadata_value(raw_text, "Query"),
                "title": _metadata_value(raw_text, "Title") or path.stem,
                "link": _metadata_value(raw_text, "Link"),
                "snippet": _metadata_value(raw_text, "Snippet"),
                "text": _clean_text(content),
            }
        )
    if not documents:
        raise ValueError(f"No .txt files found in {raw_path}")
    return documents


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 60) -> list[str]:
    """Split text by words with overlap, preferring simple deterministic chunks."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap < chunk_size")
    words = _clean_text(text).split()
    step = chunk_size - overlap
    return [" ".join(words[start : start + chunk_size]) for start in range(0, len(words), step) if words[start : start + chunk_size]]


def build_chunks(
    documents: Iterable[dict[str, str]], chunk_size: int = 450, overlap: int = 60
) -> list[dict[str, str | int]]:
    chunks: list[dict[str, str | int]] = []
    for document in documents:
        for index, text in enumerate(chunk_text(document["text"], chunk_size, overlap)):
            chunks.append(
                {
                    "chunk_id": f"{document['document_id']}_chunk_{index:03d}",
                    "document_id": document["document_id"],
                    "source_file": document["source_file"],
                    "title": document["title"],
                    "link": document["link"],
                    "chunk_index": index,
                    "text": text,
                }
            )
    return chunks


def write_jsonl(records: Iterable[dict[str, Any]], path: Path | str) -> int:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"File not found: {source}")
    with source.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prepare_corpus(
    raw_dir: Path | str = DATA_RAW,
    output_path: Path | str = DATA_PROCESSED / "chunks.jsonl",
    chunk_size: int = 450,
    overlap: int = 60,
) -> tuple[list[dict[str, str]], list[dict[str, str | int]]]:
    documents = load_corpus(raw_dir)
    chunks = build_chunks(documents, chunk_size=chunk_size, overlap=overlap)
    write_jsonl(chunks, output_path)
    return documents, chunks


def normalize_entity(value: str) -> str:
    return _clean_text(value).strip(" .,:;|[]{}()\"'")


def normalize_predicate(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", _clean_text(value).upper()).strip("_")
    return normalized[:80]


def normalize_triples(
    raw_triples: Iterable[dict[str, Any]], chunk: dict[str, Any]
) -> list[dict[str, str]]:
    """Validate and deduplicate LLM triples while retaining source evidence."""
    triples: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for raw in raw_triples:
        subject = normalize_entity(str(raw.get("subject", "")))
        predicate = normalize_predicate(str(raw.get("predicate", "")))
        obj = normalize_entity(str(raw.get("object", "")))
        evidence = _clean_text(str(raw.get("evidence", "")))
        if not subject or not predicate or not obj or len(subject) > 120 or len(obj) > 120:
            continue
        key = (subject.casefold(), predicate, obj.casefold())
        if key in seen:
            continue
        seen.add(key)
        triples.append(
            {
                "subject": subject,
                "predicate": predicate,
                "object": obj,
                "evidence": evidence,
                "chunk_id": str(chunk["chunk_id"]),
                "document_id": str(chunk["document_id"]),
                "title": str(chunk["title"]),
                "link": str(chunk.get("link", "")),
            }
        )
    return triples


def _require_openai_api_key() -> str:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Copy .env.example to .env, add your key, then rerun indexing."
        )
    return key


def extract_triples_with_openai(
    chunks: Iterable[dict[str, Any]],
    model: str = "gpt-4.1-nano",
    on_chunk_complete: Callable[[dict[str, Any], list[dict[str, str]], dict[str, int]], None] | None = None,
    initial_usage: dict[str, int] | None = None,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Extract grounded triples. This is the only stage that needs an LLM key."""
    api_key = _require_openai_api_key()
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Missing dependency: run `pip install -r requirements.txt`.") from exc

    # Keep a lab run bounded: a slow network request should not silently retry
    # for minutes or create uncertainty about the cost of the next chunk.
    client = OpenAI(api_key=api_key, timeout=30.0, max_retries=0)
    all_triples: list[dict[str, str]] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if initial_usage:
        usage.update({key: int(initial_usage.get(key, 0)) for key in usage})
    instructions = (
        "Extract factual knowledge-graph triples only from the supplied text. "
        "Use concise named entities or concrete concepts. Predicates must be short verbs or relations. "
        "Do not infer facts. Each evidence field must be a short verbatim supporting sentence from the text."
    )
    for position, chunk in enumerate(chunks, start=1):
        payload: dict[str, Any] | None = None
        for attempt in range(1, 4):
            response = client.responses.create(
                model=model,
                instructions=instructions,
                input=(
                    f"Chunk ID: {chunk['chunk_id']}\nTitle: {chunk['title']}\n\n"
                    f"Text:\n{chunk['text']}"
                ),
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "knowledge_graph_triples",
                        "strict": True,
                        "schema": TRIPLE_SCHEMA,
                    }
                },
            )
            response_usage = getattr(response, "usage", None)
            if response_usage:
                usage["input_tokens"] += int(getattr(response_usage, "input_tokens", 0) or 0)
                usage["output_tokens"] += int(getattr(response_usage, "output_tokens", 0) or 0)
                usage["total_tokens"] += int(getattr(response_usage, "total_tokens", 0) or 0)
            try:
                payload = json.loads(response.output_text)
                break
            except (AttributeError, json.JSONDecodeError):
                if attempt < 3:
                    print(f"Retrying invalid JSON for {chunk['chunk_id']} (attempt {attempt + 1}/3)", flush=True)
                else:
                    print(f"Skipping {chunk['chunk_id']} after 3 invalid JSON responses", flush=True)
                    payload = {"triples": []}
        assert payload is not None
        chunk_triples = normalize_triples(payload["triples"], chunk)
        all_triples.extend(chunk_triples)
        if on_chunk_complete:
            on_chunk_complete(chunk, chunk_triples, usage.copy())
        print(f"Processed {position}: {chunk['chunk_id']} ({len(all_triples)} triples total)", flush=True)
    return all_triples, usage


def build_graph_from_triples(triples: Iterable[dict[str, Any] | tuple[str, str, str]]) -> nx.MultiDiGraph:
    """Create a graph without losing parallel relations between the same entities."""
    graph = nx.MultiDiGraph()
    for triple in triples:
        if isinstance(triple, tuple):
            subject, predicate, obj = triple
            attributes: dict[str, Any] = {}
        else:
            subject, predicate, obj = triple["subject"], triple["predicate"], triple["object"]
            attributes = {key: value for key, value in triple.items() if key not in {"subject", "predicate", "object"}}
        graph.add_node(subject, label=subject)
        graph.add_node(obj, label=obj)
        graph.add_edge(subject, obj, key=f"{predicate}:{graph.number_of_edges(subject, obj)}", relation=predicate, **attributes)
    return graph


def save_graph(graph: nx.MultiDiGraph, path: Path | str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = nx.node_link_data(graph, edges="edges")
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_graph(path: Path | str) -> nx.MultiDiGraph:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return nx.node_link_graph(payload, directed=True, multigraph=True, edges="edges")


def find_entity(graph: nx.MultiDiGraph, query: str) -> str | None:
    normalized_query = _clean_text(query).casefold()
    exact = [str(node) for node in graph.nodes if str(node).casefold() == normalized_query]
    if exact:
        return exact[0]
    partial = [str(node) for node in graph.nodes if normalized_query in str(node).casefold()]
    return min(partial, key=len) if partial else None


def query_2hop(graph: nx.MultiDiGraph, node: str, max_hops: int = 2) -> list[dict[str, Any]]:
    """Breadth-first traversal over incoming and outgoing edges with provenance."""
    if node not in graph:
        return []
    visited = {node}
    queue: deque[tuple[str, int]] = deque([(node, 0)])
    facts: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    while queue:
        current, depth = queue.popleft()
        if depth >= max_hops:
            continue
        for source, target, key, data in list(graph.out_edges(current, keys=True, data=True)) + list(graph.in_edges(current, keys=True, data=True)):
            edge_id = (str(source), str(target), str(key))
            if edge_id not in seen_edges:
                seen_edges.add(edge_id)
                facts.append(
                    {
                        "subject": source,
                        "predicate": data.get("relation", "RELATED_TO"),
                        "object": target,
                        "evidence": data.get("evidence", ""),
                        "chunk_id": data.get("chunk_id", ""),
                        "title": data.get("title", ""),
                        "link": data.get("link", ""),
                    }
                )
            neighbor = target if source == current else source
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))
    return facts


def textualize_facts(facts: Iterable[dict[str, Any]]) -> str:
    lines = []
    for fact in facts:
        provenance = f" [{fact['title']}]" if fact.get("title") else ""
        lines.append(f"- {fact['subject']} --{fact['predicate']}--> {fact['object']}.{provenance}")
    return "\n".join(lines)
