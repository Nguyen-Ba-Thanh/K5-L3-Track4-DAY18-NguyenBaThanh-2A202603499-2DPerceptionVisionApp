# Nghiên cứu mô hình

| Thành phần | Quyết định, giấy phép và bằng chứng |
| --- | --- |
| Người chơi | YOLO11n Pose và ByteTrack của Ultralytics. Pose nano có một lượt forward cho box và 17 điểm COCO. ByteTrack có sẵn qua API tracking và giữ ID tại đầu vào của bộ chọn roster. YOLO dưới AGPL-3.0 hoặc giấy phép thương mại của Ultralytics. Ultralytics công bố 2.9M tham số, pose mAP50–95 50.0% trên COCO và 1.7 ms với T4 TensorRT10 ở 640 px. Số đó không đại diện cho video cầu lông hoặc RTX 3050 Ti. |
| Court | Huydinh1205 court YOLO11n Pose, AGPL-3.0. Trả 30 điểm có confidence. Model card ghi pose mAP50 0.995 và mAP50–95 0.199 trên validation nội bộ. Hỗ trợ camera broadcast là chính. Adapter dựa trên các hàng giao điểm vạch sân, rồi kiểm tra nhất quán bằng RANSAC. Người dùng có thể chọn court bằng tay. |
| Shuttle | TrackNetV3, MIT, gồm cả checkpoint. Mỗi forward nhận một chuỗi frame RGB và ảnh nền median khi checkpoint yêu cầu. Dùng heatmap gốc, lấy tâm thành phần liên thông quanh đỉnh. Confidence là giá trị đỉnh heatmap, chưa hiệu chuẩn xác suất. InpaintNet có thể sửa đoạn mất dấu, phiên bản này dùng missing rõ ràng để giữ dữ liệu quan sát trung thực. |
| Model tự train | Logistic regression NumPy dự đoán cảnh báo chất lượng chiếu sân từ sai số, tỷ lệ inlier và độ phủ inlier. Các tham số học từ dữ liệu tổng hợp. Được dùng làm cảnh báo kiểm tra lại trên hồ sơ calibration. |
| Phương án khác | BoT-SORT có thể đánh giá khi chuyển động camera và giao nhau là vấn đề chính. RTMPose và MediaPipe sẽ cần detector/tracker hoặc adapter bổ sung. CourtKeyNet có weights MIT và kiến trúc chuyên biệt, nhưng tích hợp thêm chuẩn tọa độ và preprocessing. Classic Hough dễ nhiễu vì đường vạch từ sân lân cận. |

Ba checkpoint và địa chỉ tải nằm tại [manifest](../models/manifest.json). Các SHA-256 ghi ở manifest là fingerprint của tệp đã tải nếu có ghi trường `sha256`. Chúng dùng để phát hiện nội dung thay đổi. Không có checksum do nhà phát hành cung cấp.

PyTorch native được chọn cho Windows và CUDA với CPU fallback. ONNX/TensorRT là các tùy chọn export được Ultralytics mô tả. Kết quả export của các checkpoint này và backend ONNX/TensorRT cho TrackNet chưa được kiểm chứng. Xem phép đo phần cứng tại [BENCHMARK](BENCHMARK.md). Các con số của model card, smoke test và đánh giá mô hình train trong lab dùng những tập đầu vào khác nhau.

## Nguồn và attribution

- [Tài liệu YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics Pose](https://docs.ultralytics.com/tasks/pose/)
- [Ultralytics Tracking](https://docs.ultralytics.com/modes/track/)
- [Ultralytics Export](https://docs.ultralytics.com/modes/export/)
- [Huydinh1205 court YOLO11n Pose](https://huggingface.co/Huydinh1205/court_yolo11n_pose)
- [CourtKeyNet](https://huggingface.co/Cracked-ANJ/CourtKeyNet)
- [Bài báo TrackNetV3 của Chen và Wang](https://doi.org/10.1145/3595916.3626370), MMAsia 2023. Bài báo đánh giá cả kiến trúc phát hiện theo chuỗi và hiệu chỉnh quỹ đạo. Repo này dùng phần phát hiện.
- [TrackNetV3](https://github.com/qaz812345/TrackNetV3), commit `6eda442ada1740573f200f836d93edc9a541ee86`. `src/vendor/tracknet.py` giữ nguyên mã kiến trúc và giấy phép MIT đi kèm.
- [Badminton-VisionAI](https://github.com/amramer/Badminton-VisionAI) dùng làm nguồn tham khảo phạm vi tính năng và clip kiểm tra cục bộ. Mã và media của dự án áp dụng giấy phép riêng của tác giả. Clip nằm ở checkout lân cận và chỉ dùng cho smoke test cục bộ.
- [streamlit-image-coordinates](https://github.com/blackary/streamlit-image-coordinates), MIT, nhận tọa độ click khi hiệu chỉnh qua giao diện. Các trường số X/Y là đường thao tác bằng bàn phím.
