# Assignment Data Mining – Dự đoán mức ưu tiên đọc bài báo khoa học

Bài tập lớn môn **Khai phá dữ liệu (Data Mining)**. Từ siêu dữ liệu của bài báo (tiêu đề, hội nghị, năm, tác giả, DOI), chương trình dự đoán điểm `priority` (số nguyên 0–5) cho từng bài trong tập kiểm thử và xuất ra file nộp bài `submission.csv`.

Phương pháp: **TF-IDF** → **K-Means** (k = 15, dùng khoảng cách tới tâm cụm làm đặc trưng) → **Random Forest Regressor** → lọc ngưỡng và làm tròn.

---

## 1. Cấu trúc thư mục

```text
assignment-data-mining-261/
├── main.py              # Toàn bộ code: đọc dữ liệu, tiền xử lý, huấn luyện, dự đoán
├── train.csv            # Tập huấn luyện: 2.494 bài, có header, phân cách bằng ';', cột Label
├── Test.csv             # Tập kiểm thử: 596 bài, KHÔNG có header, phân cách bằng ';'
├── Submission.csv       # Kết quả đã nộp (596 dòng + header: id,priority)
├── Submission.csv.zip   # Bản nén của Submission.csv
└── README.md
```

Cột dữ liệu:

| File | Các cột |
|---|---|
| `train.csv` | `id;title;venue;year;authors;doi;Label` |
| `Test.csv` | `id;title;venue;year;authors;doi` (không có dòng tiêu đề) |
| `submission.csv` (đầu ra) | `id,priority` |

---

## 2. Môi trường đã kiểm chứng

Mình đã chạy lại code với đúng môi trường dưới đây và thu được file **giống hệt từng byte** với `Submission.csv` trong repo:

| Thành phần | Phiên bản |
|---|---|
| Python | 3.13.1 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.1 |
| numpy | 2.5.4 |
| scipy | 1.18.1 |
| Hệ điều hành | macOS |

> Lưu ý: với phiên bản thư viện khác (nhất là scikit-learn), kết quả **có thể** lệch nhẹ do K-Means và Random Forest phụ thuộc vào cài đặt bên trong thư viện. Điều này **chưa được kiểm chứng**; để chắc chắn ra đúng kết quả, hãy dùng đúng các phiên bản trên.

---

## 3. Cài đặt

Mở Terminal tại thư mục repo, tạo môi trường ảo và cài thư viện với đúng phiên bản:

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install scikit-learn==1.9.1 pandas==3.1.1 numpy==2.5.4 scipy==1.18.1
```

(Trên Windows, lệnh kích hoạt là `.venv\Scripts\activate`.)

---

## 4. Chạy chương trình

Chạy **từ trong thư mục repo** (code đọc `train.csv`, `Test.csv` theo đường dẫn tương đối):

```bash
python main.py
```

Thời gian chạy khoảng 5–10 giây trên MacBook. Output mong đợi:

```text
1. Đang tải và tiền xử lý dữ liệu bằng trình đọc chống lỗi...
   => Kích thước Train thực tế: (2494, 7)
   => Kích thước Test thực tế:  (596, 6)
2. Đang xây dựng bộ đặc trưng TF-IDF...
3. Đang thực hiện Phân cụm (Clustering)...
4. Đang huấn luyện mô hình Hồi quy (Random Forest)...
5. Đang dự đoán và xuất kết quả (Quy đổi về số nguyên 0-5)...

✅ HOÀN TẤT! File 'submission.csv' đã sẵn sàng với đúng 596 bài báo.
```

Kết quả: file `submission.csv` gồm header `id,priority` và 596 dòng.

### ⚠️ Lưu ý về tên file trên macOS / Windows

Code ghi ra `submission.csv` (chữ thường). macOS và Windows mặc định **không phân biệt hoa thường** tên file, nên lệnh chạy sẽ **ghi đè** lên `Submission.csv` có sẵn trong repo (tên file vẫn hiển thị là `Submission.csv`). Nếu muốn giữ bản gốc để so sánh, sao lưu trước khi chạy:

```bash
cp Submission.csv Submission_goc.csv
```

### Kiểm tra kết quả có khớp bản đã nộp

```bash
cmp submission.csv Submission_goc.csv && echo "KHỚP"
```

---

## 5. Pipeline trong `main.py`

1. **Đọc dữ liệu chống lỗi (`safe_read_csv`)**
   - Tự đoán dấu phân cách (`;` hoặc `,`) từ dòng đầu.
   - Dòng bị dư cột (do tiêu đề chứa dấu `;`) thì gộp phần dư vào cột `title`; dòng thiếu cột thì điền chuỗi rỗng.
   - Gán tên cột chuẩn: train 7 cột (có `Label`), test 6 cột.
2. **Tiền xử lý**
   - Điền rỗng cho các cột chữ, chuẩn hoá `year` về số nguyên dạng chuỗi.
   - Ghép `title + venue + year + authors + doi` thành một trường `combined_features`.
   - `Label` không đọc được thì điền tạm giá trị 3.
3. **TF-IDF**: `TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1, 2))`, chỉ `fit` trên tập train.
4. **K-Means**: `KMeans(n_clusters=15, random_state=42, n_init=10)`; khoảng cách tới 15 tâm cụm được nối thêm vào ma trận TF-IDF.
5. **Random Forest**: `RandomForestRegressor(n_estimators=300, max_depth=25, random_state=42, n_jobs=-1)`.
6. **Hậu xử lý**
   - Dự đoán < **1.6** → gán 0 (không gợi ý).
   - Còn lại làm tròn và kẹp về khoảng số nguyên **0–5**.

Các `random_state=42` đảm bảo chạy lại nhiều lần cho cùng kết quả (trong cùng môi trường).
