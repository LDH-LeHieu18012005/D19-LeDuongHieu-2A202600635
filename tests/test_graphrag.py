import tempfile
import unittest
from pathlib import Path

from src.graphrag.graphrag import (
    build_chunks,
    build_graph_from_triples,
    find_entity,
    load_corpus,
    load_graph,
    query_2hop,
    save_graph,
)


class GraphRAGTests(unittest.TestCase):
    def test_load_and_chunk_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "sample.txt"
            raw.write_text(
                "Query: demo\nTitle: Example document\nLink: https://example.com\n"
                "Full Content:\nTesla builds electric vehicles for cities.",
                encoding="utf-8",
            )
            documents = load_corpus(directory)
        chunks = build_chunks(documents, chunk_size=4, overlap=1)
        self.assertEqual(documents[0]["title"], "Example document")
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["document_id"], "sample")

    def test_parallel_relations_and_two_hop_query_survive(self):
        graph = build_graph_from_triples(
            [
                ("Tesla", "MAKES", "Vehicles"),
                ("Tesla", "INVESTS_IN", "Vehicles"),
                ("Vehicles", "USED_IN", "Cities"),
            ]
        )
        self.assertEqual(graph.number_of_edges("Tesla", "Vehicles"), 2)
        self.assertEqual(find_entity(graph, "tes"), "Tesla")
        facts = query_2hop(graph, "Tesla")
        self.assertIn("Cities", {fact["object"] for fact in facts})

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.json"
            save_graph(graph, path)
            restored = load_graph(path)
        self.assertEqual(restored.number_of_edges(), 3)


if __name__ == "__main__":
    unittest.main()
