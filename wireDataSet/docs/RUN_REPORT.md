# Báo cáo lần chạy

- Nguồn: UCI Wine, `data/raw/wine.data`, tải ngày 2026-09-15; kiểm tra được 178 dòng × 14 cột, không thiếu dữ liệu, phân bố lớp 59/71/48.
- Split phân tầng xác định: train 106, validation 37, test 35. Scaler chỉ fit trên train.
- NumPy OvR (GD toàn lô, lr=0.10, 5,000 vòng, L2=0.01): loss 0.693147 → 0.013031; validation loss 0.030801.
- Positive class = 1; chi phí cố định FN=5, FP=1. Ngưỡng validation chọn 0.40; final test: TN=23, FP=0, FN=0, TP=12; accuracy/precision/recall/F1=1.0 và cost=0.
- Final multiclass test: accuracy=1.0, macro F1=1.0.

## Cảnh báo môi trường

App Control chặn DLL của SciPy/scikit-learn trong phiên chạy này. Vì vậy bảng model comparison được tạo bằng NumPy fallback (OvR và softmax); trạng thái này được ghi minh bạch trong `outputs/run_metadata.json`. Trên môi trường không bị policy chặn, pipeline tự động chạy đúng hai model scikit-learn.
