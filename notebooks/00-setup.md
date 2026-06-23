# Notebook: Setup

Mô tả các bước khởi tạo môi trường và kiểm tra dataset.

- Kiểm tra `data/raw/` có file CSV cần thiết.
- Chạy `src/graphrag/graphrag.py` để kiểm tra module.

Ví dụ: `python -c "from src.graphrag.graphrag import load_dataset; print(load_dataset('your.csv').head())"`
