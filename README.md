# Classic Machine Learning on Tabular, Text, Image dataset

| | |
|---|---|
| Môn học | Học máy (Machine Learning) |
| Mã môn học | CO3117 |
| Học kỳ, năm học | Học kỳ I, năm học 2026-2027 (HK261) |
| Đơn vị | Khoa Khoa học và Kỹ thuật Máy tính, Trường Đại học Bách Khoa, ĐHQG-HCM |
| Giảng viên hướng dẫn | Trương Vĩnh Lân |
| Sinh viên thực hiện | Ngô Thái Minh Tiến, MSSV 2252809, tien.ngozack2004@hcmut.edu.vn |

## Mục tiêu

Xây dựng và so sánh có hệ thống các pipeline học máy trên ba loại dữ liệu, mỗi loại một bài:

| Bài | Dữ liệu | Bài toán | Notebook |
|---|---|---|---|
| 1 | **Bảng** — Hotel Booking Demand | Dự đoán booking bị hủy (nhị phân) | [`01_tabular_hotel_booking.ipynb`](notebooks/01_tabular_hotel_booking.ipynb) |
| 2 | **Văn bản** — AG News | Phân loại tin tức (4 lớp) | [`02_text_ag_news.ipynb`](notebooks/02_text_ag_news.ipynb) |
| 3 | **Ảnh** — EuroSAT RGB | Phân loại ảnh vệ tinh (10 lớp) | [`03_image_eurosat.ipynb`](notebooks/03_image_eurosat.ipynb) |

Mỗi bài thực hiện đầy đủ pipeline học máy truyền thống — **EDA → tiền xử lý → trích xuất đặc trưng → huấn luyện → đánh giá** — với từng bước cấu hình được,
và có thêm pipeline học sâu huấn luyện end-to-end (MLP cho dữ liệu bảng, fine-tune RoBERTa cho văn bản, fine-tune ConvNeXt cho ảnh) để so sánh.

Nguyên tắc đánh giá dùng chung cho cả ba bài:

- `seed = 42` ở mọi nơi; chia dữ liệu **stratified**; chỉ số của từng tập được lưu trong `results/splits/`.
- Tập **test chỉ dùng một lần** để báo cáo kết quả cuối. Mọi lựa chọn cấu hình/tham số dùng cross-validation trên train (Bài 1) hoặc tập validation tách từ train (Bài 2, 3).
- Mọi bước học từ dữ liệu (imputer, encoder, scaler, PCA, từ vựng TF-IDF…) chỉ được fit trên phần train.
- Bài 1 loại bỏ dòng trùng lặp và các cột rò rỉ nhãn khỏi cấu hình chính, đồng thời có thí nghiệm ablation cho thấy metric bị thổi phồng bao nhiêu nếu không làm vậy.

## Hướng dẫn chạy

### Trên Google Colab (khuyến nghị)

| Notebook | Mở trên Colab | Runtime | Thời gian Run all (ước lượng) |
|---|---|---|---|
| Bài 1 — dữ liệu bảng | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zackerville/ml_tabular_text_image/blob/main/notebooks/01_tabular_hotel_booking.ipynb) | CPU | ≤ 25 phút |
| Bài 2 — văn bản | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zackerville/ml_tabular_text_image/blob/main/notebooks/02_text_ag_news.ipynb) | GPU T4 | ≤ 80 phút |
| Bài 3 — ảnh | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zackerville/ml_tabular_text_image/blob/main/notebooks/03_image_eurosat.ipynb) | GPU T4 | ≤ 50 phút |

1. Mở notebook bằng nút ở trên. Với Bài 2 và Bài 3 chọn *Runtime → Change runtime type → T4 GPU*.
2. Chọn *Runtime → Run all*. Không cần thao tác gì thêm:
   - ô đầu tiên tự `git clone` repo này để lấy thư mục `modules/`;
   - **không mount Google Drive**, không cần tài khoản Kaggle hay token nào;
   - dữ liệu được tải tự động từ link công khai (ghi rõ trong từng notebook và trong bảng dưới) rồi giải nén vào `data/`;
   - mọi thư viện đều có sẵn trên Colab; notebook chỉ `pip install` khi một lệnh import thất bại.
3. Muốn chạy thử nhanh (dưới 10 phút, dùng mẫu con và ít cấu hình) thì đặt `QUICK_RUN = True` ở ô đầu tiên. Kết quả của chế độ này được ghi riêng vào `results/quick/` và `features/quick/`, không dùng để báo cáo.

### Trên máy cá nhân

```bash
git clone https://github.com/Zackerville/ml_tabular_text_image.git
cd ml_tabular_text_image
pip install -r requirements.txt          # với GPU: cài torch theo https://pytorch.org trước
python -m pytest tests                   # kiểm thử nhanh trên CPU (thêm --runslow để thử cả mô hình pretrained)
QUICK_RUN=1 python -m nbconvert --to notebook --execute notebooks/01_tabular_hotel_booking.ipynb --output out.ipynb
```

### Nguồn dữ liệu (công khai, tải tự động)

| Bài | Bộ dữ liệu | Link |
|---|---|---|
| 1 | Hotel Booking Demand (Antonio, Almeida & Nunes, 2019) | https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv |
| 2 | AG News (Zhang, Zhao & LeCun, 2015) | https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv và `test.csv` cùng thư mục |
| 2 | GloVe 100d wiki-gigaword (Pennington, Socher & Manning, 2014) | https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz |
| 3 | EuroSAT RGB (Helber et al., 2019) | https://huggingface.co/datasets/torchgeo/eurosat/resolve/c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip (dự phòng: https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1) |

## Cấu trúc thư mục

```
ml_tabular_text_image/
├── README.md
├── requirements.txt
├── notebooks/                 # front-end: 3 notebook Colab
│   ├── 01_tabular_hotel_booking.ipynb
│   ├── 02_text_ag_news.ipynb
│   └── 03_image_eurosat.ipynb
├── modules/                   # mã nguồn Python được notebook import
│   ├── config.py              # seed, QUICK_RUN, đường dẫn, link dữ liệu
│   ├── utils.py               # seed, timer, lưu/đọc .npy, cache đặc trưng, thông tin môi trường
│   ├── data.py                # tải + giải nén dữ liệu, chia stratified có lưu chỉ số
│   ├── eda.py                 # hàm EDA cho bảng / văn bản / ảnh
│   ├── evaluate.py            # metric, ResultsLogger, confusion matrix, biểu đồ so sánh
│   ├── tabular.py             # Bài 1: làm sạch, feature engineering, pipeline cấu hình được, lưới thí nghiệm
│   ├── text_features.py       # Bài 2: làm sạch văn bản, BoW/TF-IDF, GloVe, embedding Transformer
│   ├── text_models.py         # Bài 2: bộ phân loại, tinh chỉnh trên validation, fine-tune Transformer
│   ├── image_features.py      # Bài 3: HOG + màu, đặc trưng backbone pretrained (timm)
│   └── image_models.py        # Bài 3: bộ phân loại, fine-tune CNN, dự đoán có TTA
├── features/                  # đặc trưng đã trích xuất (.npy / .npz) — xem features/README.md
├── results/                   # kết quả sinh ra khi chạy
│   ├── *_results.csv          # nhật ký mọi thí nghiệm (CV / validation / test)
│   ├── *_best.json            # tóm tắt cấu hình tốt nhất của mỗi bài
│   ├── *_report_*.txt         # classification report
│   ├── figures/               # hình EDA, confusion matrix, đường cong huấn luyện
│   └── splits/                # chỉ số train / val / test để tái lập
├── reports/                   # báo cáo PDF (nộp kèm bài, không đưa lên repo)
└── tests/                     # pytest
```

## Sản phẩm

- **Báo cáo PDF:** `reports/report.pdf` — nộp kèm trong file `.zip` của bài, không đưa lên repo
- **Đặc trưng đã trích xuất (`.npy`):** GitHub Release [`features-v1`](https://github.com/Zackerville/ml_tabular_text_image/releases/tag/features-v1) — mô tả từng file trong [`features/README.md`](features/README.md)
- **Notebook Colab:** ba nút *Open in Colab* ở mục Hướng dẫn chạy

## Kết quả chính

Kết quả trên tập test của lần chạy đầy đủ trên Google Colab (GPU T4), lấy từ `results/*_best.json`. Mô hình ở mỗi hướng được chọn theo cross-validation (Bài 1) hoặc theo tập validation (Bài 2, 3), không chọn theo tập test.

| Bài | Hướng tiếp cận | Mô hình tốt nhất | Accuracy | F1 macro | Ghi chú |
|---|---|---|---|---|---|
| 1 — Hotel Booking | Truyền thống | HistGradientBoosting | 0.769 | 0.736 | F1 lớp "hủy" = 0.642, ROC-AUC = 0.843 |
| 1 — Hotel Booking | Học sâu (MLP) | MLP 512-256 | 0.804 | 0.736 | F1 lớp "hủy" = 0.603, ROC-AUC = 0.840 |
| 2 — AG News | Truyền thống (TF-IDF) | TF-IDF từ 1-2 gram + ký tự 2-5 gram, Linear SVM | 0.929 | 0.928 | |
| 2 — AG News | Embedding + bộ phân loại | RoBERTa-base (mean pooling) + MLP | 0.929 | 0.929 | |
| 2 — AG News | Fine-tune end-to-end | RoBERTa-base | 0.950 | 0.950 | 2 epoch |
| 3 — EuroSAT | Truyền thống (HOG + màu) | HOG + histogram màu, Random Forest | 0.814 | 0.802 | |
| 3 — EuroSAT | Đặc trưng pretrained + bộ phân loại | ViT-B/16 + Logistic Regression | 0.966 | 0.964 | |
| 3 — EuroSAT | Fine-tune end-to-end | ConvNeXt-Tiny | 0.985 | 0.985 | 8 epoch |

Thời gian Run all đo được trên Colab: Bài 1 hết 14.5 phút, Bài 2 hết 39.8 phút, Bài 3 hết 36.8 phút.

## Tài liệu tham khảo

1. N. Antonio, A. de Almeida, L. Nunes. *Hotel booking demand datasets*. Data in Brief, 22, 2019.
2. X. Zhang, J. Zhao, Y. LeCun. *Character-level Convolutional Networks for Text Classification*. NeurIPS 2015.
3. J. Pennington, R. Socher, C. Manning. *GloVe: Global Vectors for Word Representation*. EMNLP 2014.
4. P. Helber, B. Bischke, A. Dengel, D. Borth. *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*. IEEE JSTARS, 2019.
5. I. Corley, C. Robinson, R. Dodhia, J. M. Lavista Ferres, P. Najafirad. *Revisiting pre-trained remote sensing model benchmarks: resizing and normalization matters*. CVPR Workshops 2024.
