# Dữ liệu đầu ra

- `annotated.mp4` bắt đầu ở thời điểm 0 của clip xuất. CSV và JSON dùng timestamp giây tính từ đầu video nguồn. Chỉ số frame tính từ 0.
- `players.csv` có ID người chơi và ID ByteTrack, điểm ảnh nguồn, tọa độ mét, nguồn ước lượng chân, confidence, nửa sân, phiên bản homography, tốc độ, gia tốc, vùng sân, khoảng cách tâm và khoảng cách đồng đội khi có. Ô trống biểu thị thiếu phép đo.
- `player_keypoints.csv` trải phẳng 17 điểm COCO. `analysis.json` chứa thêm box, các góc 2D và độ nghiêng thân trong ảnh. Tọa độ keypoint với confidence thấp cần được coi là thiếu quan sát đáng tin.
- `shuttle.csv` có một dòng mỗi frame. Trạng thái hiện có là `detected` hoặc `missing`. `speed_px_s` chỉ có khi các quan sát đủ gần theo thời gian. Một số ID đoạn rally và shot là ước lượng.
- `calibration.json` chứa hai ma trận chiếu, inliers, RMS pixel, nguồn và điểm cảnh báo. `court_keypoints.json` có tên, tọa độ mét, quan sát ảnh khi có và vị trí chiếu suy ra cho cả 30 điểm.
- `shot_events.csv` là các sự kiện đổi hướng nghi ngờ. `rally_events.csv` thống kê đoạn quan sát cầu, chưa xác nhận bắt đầu, kết thúc hoặc người ghi điểm.
- `summary.json` và `analysis_report.html` tổng hợp thời gian quan sát, chuyển động, thông lượng và cảnh báo. Heatmap theo thời gian tính trọng số theo thời lượng khoảng quan sát hợp lệ.
