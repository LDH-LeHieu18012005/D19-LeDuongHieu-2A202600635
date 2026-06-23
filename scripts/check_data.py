"""Print a quick overview of the raw text corpus."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graphrag.graphrag import DATA_RAW, load_corpus


if __name__ == "__main__":
    documents = load_corpus(DATA_RAW)
    print(f"Raw documents: {len(documents)}")
    for document in documents[:5]:
        print(f"- {document['source_file']}: {document['title']}")
