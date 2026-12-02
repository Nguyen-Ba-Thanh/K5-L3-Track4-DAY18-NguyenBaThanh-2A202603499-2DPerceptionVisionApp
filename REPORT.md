# Badminton Vision AI

## 1. Ý tưởng

Ứng dụng hỗ trợ người chơi và huấn luyện viên xem lại video cầu lông quay góc cố định. Người dùng đối chiếu quỹ đạo cầu, khu vực thường di chuyển và nhịp di chuyển giữa các nửa sân. Mục tiêu thử nghiệm cho mô hình cảnh báo là F1 ≥ 0.80 trên các cấu hình camera tổng hợp giữ riêng. Trước khi ứng dụng vào phân tích trận đấu thật, cần đo riêng sai số chiếu sân, người chơi và cầu trên video có nhãn.

## 2. Dữ liệu (data card)

Dữ liệu train do script tạo từ mẫu sân 30 điểm, hình chiếu camera, nhiễu pixel, điểm mất và ngoại lai. Nhãn dương khi RMS sai số quy ngược của cả 30 giao điểm không vượt 0.20 m so với phép chiếu đã biết. Nguồn ở cấp nhóm camera gắn với seed cố định, chia trước khi sinh quan sát nhiễu. Train gồm 8 nhóm và 305 phép khớp hợp lệ trên 360 ví dụ. Val gồm 3 nhóm và 116 phép khớp hợp lệ trên 135 ví dụ. Test gồm 12 ví dụ từ 3 nhóm camera khác. Bộ tổng hợp không chứa hình ảnh người thật. Clip Japan Open 2024 ở checkout [Badminton-VisionAI](https://github.com/amramer/Badminton-VisionAI) chỉ dùng để kiểm tra tích hợp cục bộ, ngoài bộ train, val và test của mô hình cảnh báo.

## 3. Model và train

Logistic regression NumPy học cảnh báo chất lượng calibration từ RMS pixel chuẩn hóa, tỷ lệ điểm inlier, độ phủ mặt sân và tỷ lệ đồng thuận. Train bằng gradient descent CPU trong 301 lượt trên Windows Python 3.11. Chọn ngưỡng tối đa hóa F1 trên val và chốt ở 0.50. [Train log](docs/train-log.csv) và [tham số](models/court_quality.json) lưu trong repo. YOLO11n Pose, court YOLO11n Pose và TrackNetV3 dùng checkpoint pretrained theo [model card và attribution](docs/MODEL_RESEARCH.md).

## 4. Đo trung thực

Kết quả test: F1 = 0.875

Đánh giá sau khi chốt tham số và ngưỡng trên 12 ví dụ tổng hợp độc lập theo nhóm camera. Accuracy 0.833, precision 0.875 và recall 0.875, với 7 true positive, 1 false positive và 1 false negative. Ba phép khớp bị RANSAC từ chối được tính là âm. [Log từng ví dụ](docs/test-metrics.txt) và [ảnh rà toàn bộ test](docs/quality-test/test-overview.png).

- [Camera 52, ví dụ 0](docs/quality-test/error_52_0.png) là false negative. Một điểm cam nằm xa vạch trong nửa gần và làm giảm tỷ lệ đồng thuận. Phần lớn vạch vàng sau khớp vẫn gần biên xanh, đủ tiêu chí sai số tổng hợp, nhưng điểm mô hình 0.495 thấp hơn ngưỡng 0.50.
- [Camera 52, ví dụ 3](docs/quality-test/error_52_3.png) là false positive. Các điểm có độ trôi hệ thống theo chiều sâu. Vạch vàng ở nửa gần nghiêng và lệch biên xanh dù nhiều điểm cam khớp với giả thuyết đi cùng nhau. Điều này cho thấy tỷ lệ inlier cao có thể cùng tồn tại với sai số mét vượt 0.20 m.

![Ví dụ false negative và ngoại lai ở nửa gần](docs/quality-test/error_52_0.png)

![Ví dụ false positive và lệch vạch ở nửa gần](docs/quality-test/error_52_3.png)

Kết quả chỉ áp dụng cho cảnh báo hình học trên mẫu tổng hợp nhỏ. [Benchmark trên clip thật](docs/BENCHMARK.md) đo thông lượng và số quan sát từ model. Độ chính xác trên clip thật cần nhãn độc lập.

## 5. App

Streamlit cho chọn clip, hiệu chỉnh sân tự động hoặc đánh dấu điểm tương ứng, bật lớp video và xem lại quỹ đạo theo đoạn quan sát. Hệ thống hiển thị camera projection, skeleton, ID ẩn danh, minimap, heatmap và quãng đường ước tính cho các khoảng được quan sát liên tục. Có xuất MP4, CSV, JSON, PNG và báo cáo HTML. Demo dùng hình ảnh do ứng dụng dựng từ tọa độ đo. [Xem chuyển động trên minimap](docs/demo/minimap.gif).

## 6. Thử nghiệm thêm (tuỳ chọn)

Hai lượt CPU và CUDA đo trên cùng đoạn 120 frame 1080p, lần lượt đạt 5.30 và 14.15 FPS end-to-end. Một biến thể 720p làm tối và blur khiến TrackNet trả missing trên cả 60 frame. Xem cấu hình và log trong [benchmark](docs/BENCHMARK.md).

## 7. Hạn chế và bước tiếp

Clip thiếu sáng, góc camera ngang, che khuất hoặc đổi góc có thể làm mất ID và giảm độ tin cậy của hình chiếu. Máy quay cố định và vạch rõ tạo điều kiện tốt hơn. Ưu tiên gán nhãn thủ công trên video nhiều sân rồi đo recall người chơi, sai số quỹ đạo cầu và độ liên tục ID. Phân loại cú đánh, suy ra điểm số và tái dựng 3D cần dữ liệu bổ sung.

## 8. Cách chạy lại

Từ gốc repo dùng Python 3.11 và làm theo lệnh cài đặt ở [README](README.md#badminton-vision-ai). Thiết lập inference ở `config/default.yaml`. Checkpoint tải theo `models/manifest.json` và tham số lab đã lưu tại `models/court_quality.json`.

```powershell
python scripts/download_models.py
python -m scripts.train_quality train
python -m scripts.train_quality test
python -m pytest -q
python -X utf8 verify.py
python -m streamlit run app.py --server.port 8518
```
