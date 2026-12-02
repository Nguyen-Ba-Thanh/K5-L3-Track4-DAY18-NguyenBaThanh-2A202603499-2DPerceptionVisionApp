# Kiến trúc

```mermaid
flowchart LR
    A[Video và timestamps] --> B[YOLO11 Pose và ByteTrack]
    A --> C[TrackNetV3 theo cửa sổ frame]
    A --> D[YOLO Court hoặc điểm thủ công]
    D --> E[RANSAC và kiểm tra hình học]
    E --> H[Cảnh báo kiểm tra calibration]
    B --> F[Chọn roster từ nửa sân và lịch sử]
    E --> F
    F --> G[Chiếu ước lượng vị trí chân]
    C --> I[Quan sát cầu và đoạn đổi hướng]
    G --> J[Video, minimap, heatmap, thống kê]
    I --> J
    J --> K[Streamlit, CSV, JSON, HTML]
```

PyAV giải mã theo thứ tự hiển thị và giữ PTS. TrackNet xử lý đầy đủ frame theo nhóm liên tiếp và padding nhóm cuối. Người chơi và quả cầu có thể được quan sát ở các frame khác nhau. Mỗi người trong roster có một ID ứng dụng gắn với ID của tracker. ID ứng dụng chỉ được chuyển sang track mới khi vị trí và khoảng vắng đủ gần. Thống kê cắt đoạn khi ID tracker đổi, calibration thay đổi, timestamp có lỗ hoặc bước dịch chuyển vượt ngưỡng.

Calibrate khớp từ mét sang pixel để dùng ngưỡng RANSAC có ý nghĩa trực quan. Sau khi kiểm tra sai số, độ phủ inlier và tứ giác chiếu, ma trận nghịch đảo được dùng cho chân người chơi. Bản đồ chạy đồng bộ trong video H.264. Dữ liệu phân tích giữ tọa độ nguồn và timestamp theo video gốc.

Mã chạy từ `app.py` hoặc `python -m src.pipeline`. Cấu hình nằm trong `config/default.yaml`. Mô hình tự train chỉ phát cảnh báo hiệu chỉnh. Ước lượng hình học vẫn dựa trên điểm thực và các kiểm tra xác định.
