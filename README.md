# GraphRAG — Lab Day 19

Pipeline hiện dùng 70 tài liệu nguồn tại `data/raw/`:

```text
data/raw/*.txt -> chunks.jsonl -> LLM triples -> knowledge_graph.json -> truy vấn 2-hop
```

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Bước chạy không cần API key

```powershell
python scripts/check_data.py
python scripts/prepare_corpus.py
python -m unittest discover -s tests
```

Lệnh chuẩn bị tạo các file dẫn xuất trong `data/processed/`:

- `chunks.jsonl`: chunk, id nguồn, tiêu đề và link để truy vết dẫn chứng.
- `corpus_manifest.json`: số văn bản và chunk.

## Bước cần OpenAI API key

Sau khi tạo chunks, copy `.env.example` thành `.env`, điền `OPENAI_API_KEY`, rồi chạy thử ít chunk trước để kiểm soát chi phí:

```powershell
python scripts/index_graphrag.py --limit 5
```

Khi ổn, bỏ `--limit` để index toàn bộ corpus:

```powershell
python scripts/index_graphrag.py
python scripts/query_graph.py Tesla
```

Indexer mặc định dùng `gpt-4.1-nano` để tiết kiệm chi phí; có thể đổi model bằng `--model <ten-model>`. Indexer lưu `triples.jsonl`, `knowledge_graph.json` và `index_summary.json`. Graph là `NetworkX.MultiDiGraph`, vì vậy nhiều quan hệ giữa cùng một cặp thực thể vẫn được giữ lại.

`data/raw/`, `data/processed/` và `.env` đều bị Git bỏ qua để tránh commit corpus lớn, kết quả sinh ra hoặc API key.
