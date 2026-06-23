"""Create reproducible chunks from the raw corpus. No API key is required."""

from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graphrag.graphrag import DATA_PROCESSED, prepare_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare raw .txt documents for GraphRAG indexing.")
    parser.add_argument("--chunk-size", type=int, default=450, help="Words per chunk (default: 450).")
    parser.add_argument("--overlap", type=int, default=60, help="Overlapping words (default: 60).")
    args = parser.parse_args()

    output = DATA_PROCESSED / "chunks.jsonl"
    documents, chunks = prepare_corpus(chunk_size=args.chunk_size, overlap=args.overlap, output_path=output)
    manifest = {
        "documents": len(documents),
        "chunks": len(chunks),
        "chunk_size_words": args.chunk_size,
        "overlap_words": args.overlap,
    }
    (DATA_PROCESSED / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {manifest['chunks']} chunks from {manifest['documents']} documents.")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
