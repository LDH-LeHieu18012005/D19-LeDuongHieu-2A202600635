# GraphRAG với Tech Company Corpus — Báo cáo kết quả

## Phạm vi chạy

Pipeline đã chuẩn bị toàn bộ **70 tài liệu / 807 chunks**. Do một response API không hợp lệ và kết nối API sau đó không ổn định, bản nộp này chốt trên **411/807 chunks (50,9%)** đã được checkpoint thành công. Chunk `doc_50_chunk_011` được ghi nhận là skipped sau lỗi JSON; toàn bộ kết quả bên dưới dùng đúng scope này.

| Metric | Kết quả |
| --- | ---: |
| Model trích xuất | `gpt-4.1-nano` |
| Chunks đã index | 411 / 807 |
| Chunks skipped | 1 |
| Triples | 3.737 |
| Nodes / edges | 5.778 / 3.737 |
| Input / output tokens | 385.324 / 198.404 |
| Tổng tokens | 583.728 |
| Thời gian index tích lũy | 1.789,519 giây (khoảng 29,8 phút) |

## 1. Entity extraction, graph construction, và query answering

- **Entity vs thuộc tính:** entity là thực thể/khái niệm có thể tham gia nhiều quan hệ (ví dụ `China`, `Sales of EVs`); thuộc tính mô tả node hoặc cạnh. Pipeline lưu bằng chứng, `chunk_id`, tiêu đề và link trên cạnh để truy vết nguồn.
- **Deduplication:** cùng một triple lặp lại trong một chunk bị loại trong `normalize_triples`; nhờ vậy graph không phình lên bởi bản sao. `MultiDiGraph` vẫn giữ các quan hệ khác nhau giữa cùng một cặp node.
- **BFS vs vector retrieval:** Flat RAG xếp hạng passage theo độ giống từ vựng; BFS bắt đầu tại entity, duyệt cạnh vào/ra tối đa 2 hop và trả về relation có provenance. Vì vậy BFS phù hợp khi cần chuỗi quan hệ, còn vector retrieval phù hợp để tìm văn bản liên quan.

## 2. Pipeline đã triển khai

```text
data/raw/*.txt -> chunks.jsonl -> OpenAI triples.jsonl -> NetworkX MultiDiGraph -> 2-hop BFS query
```

- Chuẩn bị corpus: `scripts/prepare_corpus.py`
- Index có checkpoint/resume: `scripts/index_graphrag.py --resume`
- Dựng lại graph từ triples checkpoint: `scripts/build_graph.py`
- Truy vấn 2-hop: `scripts/query_graph.py <entity>`
- Kiểm thử: `python -m unittest discover -s tests -v` — **2/2 pass**.

## 3. Ảnh đồ thị tri thức

![GraphRAG knowledge graph preview](knowledge_graph_411_chunks.png)

Ảnh là preview 20 relation để dễ đọc; `data/processed/knowledge_graph.json` lưu toàn bộ 3.737 edges đã checkpoint.

## 4. So sánh Flat RAG và GraphRAG

Bảng 20 câu hỏi source-grounded, kết quả từng câu và phương pháp scoring nằm tại [benchmark_411_chunks.md](benchmark_411_chunks.md).

| Hệ thống | Kết quả |
| --- | ---: |
| Flat RAG (TF-IDF, top-1 chunk trên prepared corpus) | 10 / 20 |
| GraphRAG (entity matching + BFS 2-hop) | 20 / 20 |

Đây là **retrieval/grounding benchmark**, không phải đo hallucination của câu trả lời do LLM sinh ra. Vì vậy báo cáo không khẳng định “Flat RAG hallucinate” nếu chưa có bước answer-generation và chấm người/ground truth riêng; nó chỉ cho thấy GraphRAG trả được đúng relation/object đã lưu trong graph trên 20 fact kiểm tra.

## 5. Chi phí và thời gian

OpenAI client trả về 385.324 input tokens và 198.404 output tokens (tổng 583.728). Thời gian index tích lũy là khoảng 29,8 phút. Giá tiền không được suy diễn ở đây vì phụ thuộc bảng giá model tại thời điểm chạy; token usage là số liệu có thể kiểm chứng từ `data/processed/index_summary.json`.

## Hạn chế và tái lập full corpus

Bản này hoàn thành mọi artifact theo scope 411 chunks, nhưng **chưa phải index full 807 chunks**. Khi kết nối OpenAI ổn định, lệnh sau tiếp tục từ checkpoint mà không làm lại 411 chunks đã xong:

```powershell
python scripts/index_graphrag.py --resume
python scripts/build_graph.py
python scripts/render_graph.py --output reports/knowledge_graph_full.png
python scripts/evaluate_graphrag.py --limit 20 --output reports/benchmark_full.md
```
