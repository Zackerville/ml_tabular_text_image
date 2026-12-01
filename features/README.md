# features/ — đặc trưng đã trích xuất

Thư mục này chứa các file đặc trưng do ba notebook sinh ra khi chạy. Các file `.npy` / `.npz` **không được commit vào git**
(GitHub giới hạn 100 MB mỗi file); bản sinh ra từ lần chạy đầy đủ trên Google Colab được đưa lên GitHub Releases.

**Link tải (GitHub Release `features-v1`):** `https://github.com/Zackerville/ml_tabular_text_image/releases/tag/features-v1`

Release gồm ba file nén, mỗi file giải nén ra thư mục `features/`: `bai1_features.zip` (Bài 1, 30 MB), `bai2_features.zip` (Bài 2, 855 MB) và `bai3_features.zip` (Bài 3, 603 MB); dung lượng ghi theo kích thước sau giải nén.

## Quy ước

- Tên file: `{task}_{method}_{split}.npy`, với `task ∈ {tabular, text, image}` và `split ∈ {train, val, test}`.
- Nhãn: `{task}_labels_{split}.npy` (Bài 1: `tabular_hotel_{train,test}_y.npy`).
- Embedding và đặc trưng lớn được lưu kiểu **float16** để giảm một nửa dung lượng; khi đọc lại bằng `modules.utils.load_npy` chúng được đổi về float32.
- Thứ tự dòng của mỗi file khớp với chỉ số lưu trong `results/splits/*.json` (seed 42, stratified).
- Chạy với `QUICK_RUN` thì file nằm ở `features/quick/` và không dùng để báo cáo.

Đọc một bộ đặc trưng:

```python
from modules import utils
X_train = utils.load_npy("text_distilbert_mean_train")   # float32, shape (108000, 768)
y_train = utils.load_npy("text_labels_train")
```

## Danh sách file

Cột *shape* ghi theo lần chạy đầy đủ trên Google Colab.

### Bài 1 — Hotel Booking Demand (`notebooks/01_tabular_hotel_booking.ipynb`)

| Tên file | Phương pháp | Shape | dtype | Mô tả |
|---|---|---|---|---|
| `tabular_hotel_train_X.npy` | imputer → one-hot → StandardScaler | (66567, 90) | float32 | Ma trận đặc trưng sau tiền xử lý của tập train (bộ tiền xử lý fit trên train) |
| `tabular_hotel_test_X.npy` | như trên, chỉ `transform` | (16642, 90) | float32 | Ma trận đặc trưng của tập test |
| `tabular_hotel_train_y.npy`, `tabular_hotel_test_y.npy` | — | (n,) | int8 | Nhãn `is_canceled` |
| `tabular_hotel_feature_names.json` | — | 90 tên | — | Tên các cột của ma trận đặc trưng |

### Bài 2 — AG News (`notebooks/02_text_ag_news.ipynb`)

Số dòng: train 108.000, val 12.000, test 7.600.

| Tên file | Phương pháp | Shape (train) | dtype | Mô tả |
|---|---|---|---|---|
| `text_labels_{split}.npy` | — | (108000,) | int8 | Nhãn 0–3: World, Sports, Business, Sci/Tech |
| `text_tfidf_w1-2_{split}.npz` | TF-IDF, n-gram từ 1–2, `min_df=2`, `sublinear_tf` | (108000, \|V\|) | float32, thưa (CSR) | Đặc trưng truyền thống; lưu bằng `scipy.sparse.save_npz` vì quá lớn để lưu dày đặc |
| `text_tfidf_svd300_{split}.npy` | TruncatedSVD 300 chiều của TF-IDF trên | (108000, 300) | float16 | Bản dense của đặc trưng truyền thống (LSA) |
| `text_glove100_mean_{split}.npy` | GloVe 100d, trung bình vector từ | (108000, 100) | float16 | Embedding tĩnh |
| `text_glove100_tfidf_{split}.npy` | GloVe 100d, trung bình có trọng số TF-IDF | (108000, 100) | float16 | IDF ước lượng trên train |
| `text_distilbert_mean_{split}.npy` | `distilbert-base-uncased`, mean pooling | (108000, 768) | float16 | Embedding ngữ cảnh, mô hình đóng băng |
| `text_distilbert_cls_{split}.npy` | `distilbert-base-uncased`, vector [CLS] | (108000, 768) | float16 | Cùng lần chạy mô hình với bản mean |
| `text_minilm_{split}.npy` | `sentence-transformers/all-MiniLM-L6-v2`, mean pooling + chuẩn hoá L2 | (108000, 384) | float16 | Embedding câu |
| `text_roberta_mean_{split}.npy` | `roberta-base`, mean pooling | (108000, 768) | float16 | Embedding ngữ cảnh, mô hình đóng băng |

### Bài 3 — EuroSAT RGB (`notebooks/03_image_eurosat.ipynb`)

Số dòng: train 19.440, val 2.160, test 5.400.

| Tên file | Phương pháp | Shape (train) | dtype | Mô tả |
|---|---|---|---|---|
| `image_labels_{split}.npy` | — | (19440,) | int8 | Nhãn 0–9 theo thứ tự chữ cái của tên lớp |
| `image_hogcolor_{split}.npy` | HOG (9 hướng, ô 8×8, khối 2×2) + histogram HSV 16 bin/kênh + LBP | (19440, 1822) | float16 | Đặc trưng truyền thống: cột 0–1763 HOG, 1764–1811 màu, 1812–1821 LBP |
| `image_resnet50_{split}.npy` | `resnet50.tv2_in1k`, ảnh 224 | (19440, 2048) | float16 | Đặc trưng sau pooling, backbone đóng băng |
| `image_efficientnet_b0_{split}.npy` | `efficientnet_b0.ra_in1k`, ảnh 224 | (19440, 1280) | float16 | như trên |
| `image_convnext_tiny_{split}.npy` | `convnext_tiny.fb_in22k_ft_in1k`, ảnh 224 | (19440, 768) | float16 | như trên |
| `image_vit_base_{split}.npy` | `vit_base_patch16_224.augreg2_in21k_ft_in1k`, ảnh 224 | (19440, 768) | float16 | như trên |
| `image_dinov2_vits14_{split}.npy` | `vit_small_patch14_dinov2.lvd142m`, ảnh 224 | (19440, 384) | float16 | Backbone tự giám sát |
| `image_resnet50_s64_{split}.npy` | `resnet50.tv2_in1k`, ảnh 64 (không phóng to) | (19440, 2048) | float16 | Ablation kích thước đầu vào |
| `image_resnet50_s128_{split}.npy` | `resnet50.tv2_in1k`, ảnh 128 | (19440, 2048) | float16 | Ablation kích thước đầu vào |
