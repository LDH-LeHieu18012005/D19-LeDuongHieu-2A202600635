# GraphRAG Indexing Cost and Time — Pilot Run

## Measured run

| Metric | Value |
| --- | ---: |
| Model | `gpt-4.1-nano` |
| Indexed scope | 5 of 807 prepared chunks (70-document corpus) |
| Extracted triples | 39 |
| Knowledge-graph nodes / edges | 66 / 39 |
| Input tokens | 3,445 |
| Output tokens | 2,049 |
| Total tokens | 5,494 |
| Wall-clock indexing time | 25.9 seconds |

The token counts above are emitted by the API client and the elapsed time was measured for the successful terminal command. Token prices vary by provider pricing and date, so this report records token usage rather than asserting a monetary amount.

## Reproduce

```powershell
# Build chunks without using an API
python scripts/check_data.py
python scripts/prepare_corpus.py

# Pilot index (the command used for this report)
python scripts/index_graphrag.py --limit 5

# Full-corpus index — this makes 807 sequential API requests and can take substantial time/cost
python scripts/index_graphrag.py

# Regenerate submit-ready artifacts after either index
python scripts/render_graph.py
python scripts/evaluate_graphrag.py --limit 20
```

## Limitations and next step

The graph and benchmark currently cover only the five pilot chunks. They demonstrate the complete pipeline and capture actual API usage, but they are not a valid full-corpus cost estimate or final 20-question comparison across all 70 documents. Run the full index, then regenerate the PNG and benchmark to complete that scope.
