# Flat RAG vs GraphRAG — Pilot Benchmark

## Method

- **Dataset scope:** GraphRAG uses the current indexed graph; the Flat RAG baseline searches all prepared corpus chunks, which gives the baseline broader text coverage during this pilot.
- **Questions:** 20 grounded factual prompts generated from persisted triples; each has a source-evidence field.
- **Flat RAG baseline:** TF-IDF retrieves one text chunk. A result is correct only if that chunk contains every alphanumeric term of the expected object.
- **GraphRAG:** case-insensitive entity match followed by 2-hop BFS. A result is correct only if the exact persisted predicate and object are returned.
- This is a retrieval/grounding evaluation, not a generative-answer hallucination study; it deliberately makes no unsupported claim about hallucination rates.

## Results

- Flat RAG retrieval: **10/20** grounded facts recovered.
- GraphRAG 2-hop traversal: **20/20** persisted facts recovered.

| # | Question | Expected fact object | Flat RAG top chunk | GraphRAG answer |
| ---: | --- | --- | --- | --- |
| 1 | What does the corpus say that electric vehicle market in the United States has grown from? | a few thousand vehicles in 2010 | doc_1_chunk_000 (✓) | electric vehicle market in the United States --HAS_GROWN_FROM--> a few thousand vehicles in 2010 (✓) |
| 2 | What does the corpus say that electric vehicle market in the United States sold? | more than 315,000 vehicles annually from 2018 to 2020 | doc_1_chunk_000 (✓) | electric vehicle market in the United States --SOLD--> more than 315,000 vehicles annually from 2018 to 2020 (✓) |
| 3 | What does the corpus say that electric share of new vehicle sales in 2020 was approximately? | 2.4% | doc_1_chunk_000 (✓) | electric share of new vehicle sales in 2020 --WAS_APPROXIMATELY--> 2.4% (✓) |
| 4 | What does the corpus say that electric share of new vehicle sales in 2019 was about? | 2% | doc_1_chunk_000 (✓) | electric share of new vehicle sales in 2019 --WAS_ABOUT--> 2% (✓) |
| 5 | What does the corpus say that states with ZEV regulations had? | a combined new electric vehicle share of 5% | doc_1_chunk_000 (✓) | states with ZEV regulations --HAD--> a combined new electric vehicle share of 5% (✓) |
| 6 | What does the corpus say that states with ZEV regulations had? | at least 13 more electric models available than states without such regulations | doc_1_chunk_000 (✓) | states with ZEV regulations --HAD--> at least 13 more electric models available than states without such regulations (✓) |
| 7 | What does the corpus say that states without ZEV regulations had? | an average electric vehicle share of 1.3% | doc_1_chunk_000 (✓) | states without ZEV regulations --HAD--> an average electric vehicle share of 1.3% (✓) |
| 8 | What does the corpus say that metropolitan areas with greatest electric vehicle uptake in 2020 had? | a strong mix of state, city, and utility promotion actions | doc_1_chunk_000 (✓) | metropolitan areas with greatest electric vehicle uptake in 2020 --HAD--> a strong mix of state, city, and utility prom… (✓) |
| 9 | What does the corpus say that top 11 metropolitan areas with highest uptake had? | substantial consumer incentives ranging from $1,500 to more than $5,500 | doc_1_chunk_000 (✓) | top 11 metropolitan areas with highest uptake --HAD--> substantial consumer incentives ranging from $1,500 to more than… (✓) |
| 10 | What does the corpus say that areas with highest electric vehicle uptake had? | an average 10% electric share and 935 public chargers per million population | doc_1_chunk_000 (✓) | areas with highest electric vehicle uptake --HAD--> an average 10% electric share and 935 public chargers per million p… (✓) |
| 11 | What does the corpus say that Electric vehicle markets are not? | all travelling in the same direction or at the same speed in 2024 | doc_44_chunk_001 (✗) | Electric vehicle markets --ARE_NOT--> all travelling in the same direction or at the same speed in 2024 (✓) |
| 12 | What does the corpus say that Sales of EVs continue to? | rise globally | doc_44_chunk_001 (✗) | Sales of EVs --CONTINUE_TO--> rise globally (✓) |
| 13 | What does the corpus say that Some markets are experiencing? | a significant slowdown | doc_44_chunk_001 (✗) | Some markets --ARE_EXPERIENCING--> a significant slowdown (✓) |
| 14 | What does the corpus say that Many automakers have pushed back? | their EV targets | doc_44_chunk_001 (✗) | Many automakers --HAVE_PUSHED_BACK--> their EV targets (✓) |
| 15 | What does the corpus say that Progress varies by? | segment | doc_44_chunk_001 (✗) | Progress --VARIES_BY--> segment (✓) |
| 16 | What does the corpus say that Electric commercial vehicles are set for? | another blistering year | doc_44_chunk_001 (✗) | Electric commercial vehicles --ARE_SET_FOR--> another blistering year (✓) |
| 17 | What does the corpus say that Segments like buses and two- and three-wheelers are already reaching? | very high levels of electrification | doc_44_chunk_001 (✗) | Segments like buses and two- and three-wheelers --ARE_ALREADY_REACHING--> very high levels of electrification (✓) |
| 18 | What does the corpus say that China still dominates? | the global EV market | doc_44_chunk_001 (✗) | China --STILL_DOMINATES--> the global EV market (✓) |
| 19 | What does the corpus say that Sales of EVs are rising quickly? | elsewhere | doc_10_chunk_001 (✗) | Sales of EVs --ARE_RISING_QUICKLY--> elsewhere (✓) |
| 20 | What does the corpus say that Developing economies are experiencing? | record sales of EVs | doc_44_chunk_001 (✗) | Developing economies --ARE_EXPERIENCING--> record sales of EVs (✓) |

## Interpretation

The graph retains relation labels and evidence provenance, so it can return an auditable fact rather than only a relevant passage. Re-run this script after a full-corpus index to refresh all results. For a claim about cases where Flat RAG hallucinates and GraphRAG is correct, add an answer-generation model and human/ground-truth scoring; the retrieval-only baseline above intentionally does not fabricate that conclusion.
