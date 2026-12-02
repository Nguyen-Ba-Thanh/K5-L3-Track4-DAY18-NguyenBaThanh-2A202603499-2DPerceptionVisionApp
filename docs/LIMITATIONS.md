# Giới hạn

- MVP ưu tiên một sân và góc nhìn cố định. Cảnh quay rất ngang, chuyển cảnh hoặc zoom nhanh có thể làm mất calibration hoặc gây gán nhầm người chơi. Kiểm tra lại đường sân trước khi đọc số liệu mét. Hiệu chỉnh tay dùng một ma trận trong cả clip.
- Điểm cổ chân chỉ là ước lượng hình chiếu điểm tiếp xúc. Nhảy, che khuất, blur và biên sân ngoài ảnh có thể làm sai khoảng cách. Tốc độ và gia tốc trên mặt sân có smoothing và giới hạn bước nhảy.
- TrackNetV3 dùng đoạn nhiều frame với nền median từ clip. Hiệu quả có thể giảm với góc quay khác tập huấn luyện. Cầu trên không có tọa độ và tốc độ pixel, chưa có tái dựng 3D. Các mất dấu được giữ trong dữ liệu.
- Đổi hướng là heuristic dựa trên vận tốc trong ảnh. Rally chưa xác nhận theo luật trận đấu. Phân loại cú đánh, gán người đánh, IN/OUT, điểm số và thời gian hồi vị sau cú đánh chưa xác minh.
- Đánh đôi có hai slot mỗi nửa sân và khoảng cách đồng đội khi cùng quan sát được. Cần tập riêng để đo ID switch khi hai người giao nhau.
- Video xuất dùng H.264 và bỏ âm thanh. Làm mờ đầu qua pose/detection là hỗ trợ riêng tư cục bộ. Rà từng frame trước khi chia sẻ.
- Test mô hình cảnh báo dùng hình học tổng hợp. Độ chính xác detection, pose, tracking và minimap trên video thật cần nhãn độc lập theo từng nguồn.
