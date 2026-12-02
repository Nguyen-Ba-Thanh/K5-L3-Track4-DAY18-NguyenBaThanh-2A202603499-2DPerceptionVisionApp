# Lộ trình

1. Tuyển chọn video từ nhiều sân quay có quyền dùng. Gán nhãn sân, vị trí cầu và người chơi theo nguồn, rà test từng frame.
2. Đo median error theo pixel, P/R/F1 của shuttle, độ liên tục ID và sai số vị trí chân trên sân. Kiểm thử riêng điều kiện thiếu sáng, góc nghiêng và đánh đôi.
3. Đo sai số cảnh báo calibration trên camera thật. Tách cảnh, thử BoT-SORT, bám chuyển động camera để cải thiện calibration tự động.
4. Đánh giá InpaintNet hoặc nội suy ngắn với nhãn riêng cho từng trạng thái. Mở rộng mô hình shot/rally sau khi có nhãn phù hợp.
5. Đo công bằng PyTorch FP32, FP16 và ONNX với cùng đầu vào và ngưỡng. Đánh giá TensorRT và tái dựng 3D khi phần cứng và dữ liệu cho phép.
