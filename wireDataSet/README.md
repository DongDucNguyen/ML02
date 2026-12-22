# Logistic Regression — Wine classification

## Cấu trúc

`data/raw/` giữ bản dữ liệu Wine nguyên gốc tải từ UCI; `data/processed/` là CSV đã đặt tên cột; `src/` là mã tái lập; `notebooks/` là bài nộp; `outputs/` chứa bảng, đồ thị, và metadata của lần chạy. `.venv/` là môi trường cục bộ (không cần nộp).

## Chạy lại hoàn toàn

Trong PowerShell tại thư mục dự án:

```powershell
.\.venv\Scripts\python.exe src\run_analysis.py
.\.venv\Scripts\jupyter.exe notebook notebooks\logistic_regression_assignment.ipynb
```

Mã dùng tách phân tầng xác định 60/20/20. `StandardScaler` chỉ fit trên tập train. Tập test không được dùng để chọn siêu tham số hay ngưỡng.

## Lựa chọn mô hình

Wine có 178 quan sát, 13 thuộc tính hóa học và 3 giống nho (59/71/48). Vì là đa lớp, bài làm đáp ứng được cả phần OvR-và-multinomial lẫn phần ngưỡng: lớp dương là `class_1`; các lớp 2–3 vẫn được giữ khi huấn luyện softmax. Hàm chi phí đã cố định trước khi xem test: FN = 5, FP = 1.

Mã NumPy triển khai sigmoid, negative log-likelihood, gradient descent toàn lô và một logistic nhị phân cho mỗi lớp. Objective được vẽ là trung bình binary log loss có L2 (không phạt intercept). Điểm OvR được chuẩn hoá chỉ khi cần phân phối hợp lệ để tính multiclass log loss; nhãn dự đoán theo score OvR lớn nhất.

Lưu ý: App Control trên máy hiện chặn DLL của SciPy/scikit-learn. Mã ưu tiên chạy `OneVsRestClassifier(LogisticRegression)` và `LogisticRegression` khi scikit-learn nạp được; nếu policy chặn nó, `outputs/run_metadata.json` sẽ ghi rõ `NumPy fallback` và dùng hai triển khai NumPy tương đương để pipeline vẫn tái lập. Không nên gọi kết quả fallback là kết quả scikit-learn trong bài nộp.
