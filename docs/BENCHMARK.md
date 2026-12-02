# Benchmark cục bộ

Môi trường Windows, Intel Core i7-12700H, NVIDIA GeForce RTX 3050 Ti Laptop 4 GB, PyTorch 2.6.0 CUDA 12.4. Input là đoạn 2–6 giây của clip Japan Open 2024 trong bản checkout tham khảo. Hai lượt độc lập chạy cùng 120 frame 1920 × 1080, cùng config 960 px cho người chơi, 640 px cho sân và TrackNet 512 × 288. Đo gồm đọc video, chuẩn bị nền, load model, inference, annotate và xuất sản phẩm.

| Thiết bị | Tổng thời gian | FPS end-to-end | Player / court / shuttle | RAM đỉnh lấy mẫu | VRAM allocated đỉnh | GPU tải trung bình |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| RTX 3050 Ti | 8.48 s | 14.15 | 1.93 / 1.71 / 1.24 s | 1474.9 MiB | 430.4 MiB | 23.7% |
| CPU | 22.64 s | 5.30 | 8.35 / 1.72 / 9.07 s | 1308.9 MiB | N/A | N/A |

Các thời gian thành phần là thời gian tại biên adapter, gồm tiền xử lý và hậu xử lý. RAM lấy mẫu mỗi 0.2 giây theo RSS; VRAM là đỉnh vùng PyTorch cấp phát, khác mức VRAM driver hoặc toàn thiết bị. GPU utilization lấy mẫu toàn thiết bị, có thể gồm ứng dụng khác. Mỗi cấu hình chạy một lần và gồm thời gian khởi động.

Hai lượt cùng xuất 234 dòng quan sát người chơi và 114 frame cầu được model đánh dấu detected. Một lượt CUDA dài 8 giây xử lý 240 frame với 474 dòng người chơi, 228 frame detected và 17.62 FPS. Các đếm này là đầu ra model. Video kiểm tra chưa có nhãn độc lập để tính recall hoặc precision.

Biến thể giảm kích thước 720p, giảm sáng 45% và blur ngang 9 px trên đoạn 2–4 giây chạy được qua toàn bộ pipeline. Hệ thống xuất 109 dòng người chơi và 0/60 phát hiện cầu. Đây là tình huống TrackNet mất quan sát thực tế trong kiểm tra độ nhạy, với tất cả frame cầu trả trạng thái `missing`.

## Chạy lại

Đặt clip `badminton_Japan_Open_2024.mp4` trong `data/samples/` từ checkout tham khảo đã có. Có thể thay bằng video hợp lệ khác để đo phần cứng.

```powershell
python -m scripts.verify_models data/samples/badminton_Japan_Open_2024.mp4 --at 2
python -m scripts.benchmark data/samples/badminton_Japan_Open_2024.mp4 --start 2 --stop 6 --device cuda:0 --output outputs/bench-gpu
python -m scripts.benchmark data/samples/badminton_Japan_Open_2024.mp4 --start 2 --stop 6 --device cpu --output outputs/bench-cpu
```

- [Đầu ra CUDA](benchmark-gpu.json)
- [Đầu ra CPU](benchmark-cpu.json)
- [Lượt 1080p dài 8 giây](benchmark-8s.json)
- [Biến thể 720p tối và blur](benchmark-720p.json)
