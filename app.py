"""Streamlit workbench for analyzing local badminton footage."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
from PIL import Image
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates
import torch

from src.geometry import POINTS
from src.media import Video
from src.pipeline import LAYERS, manual_calibration, run, settings
from src.visuals import draw_court, label, pixel

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Badminton Vision AI", layout="wide")
if "workspace" not in st.session_state:
    st.session_state.workspace = tempfile.TemporaryDirectory(prefix="badminton_")
    st.session_state.source = None
    st.session_state.result = None
    st.session_state.marks = {}
    st.session_state.click = None
work = Path(st.session_state.workspace.name)


def points_editor(frame, prefix):
    marks = st.session_state.marks
    image = frame.image.copy()
    height, width = image.shape[:2]
    selection, preview = st.columns([1, 2])
    with selection:
        st.subheader("Hiệu chỉnh sân")
        st.caption("Chọn tên giao điểm rồi bấm vị trí tương ứng trên ảnh. Ưu tiên bốn góc biên đôi và các vạch ở cả hai nửa sân.")
        names = list(POINTS)
        name = st.selectbox("Giao điểm chuẩn", names, index=0, key=f"point-{prefix}")
        x, y = marks.get(name, (width//2, height//2))
        with st.form(f"coordinates-{prefix}-{name}"):
            x = st.number_input("X trên video (px)", 0, width-1, int(x))
            y = st.number_input("Y trên video (px)", 0, height-1, int(y))
            if st.form_submit_button("Lưu tọa độ"):
                marks[name] = [x, y]
        if st.button("Xóa điểm đã chọn", disabled=name not in marks):
            marks.pop(name, None)
        if st.button("Xóa toàn bộ điểm", disabled=not marks):
            marks.clear()
        st.write(f"{len(marks)} điểm đã đánh dấu")
    valid = False
    if len(marks) >= 4:
        try:
            calibration = manual_calibration(marks, image.shape)
            draw_court(image, calibration)
            selection.success(f"Sai số khớp {calibration.error_px:.1f} px trên {calibration.inliers} điểm.")
            valid = True
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            selection.warning(str(exc))
    for key, point in marks.items():
        cv2.circle(image, pixel(point), 7, (80,240,255), -1)
        label(image, str(list(POINTS).index(key)), pixel(np.array(point)+[6,-6]))
    preview_width = min(720, width)
    resized = cv2.resize(image, (preview_width, round(height*preview_width/width)))
    with preview:
        click = streamlit_image_coordinates(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)),
                                            key=f"court-click-{prefix}", width="content", cursor="crosshair")
    if click and click != st.session_state.click:
        st.session_state.click = click
        marks[name] = [min(width-1, round(click["x"]*width/click.get("width", resized.shape[1]))),
                       min(height-1, round(click["y"]*height/click.get("height", resized.shape[0])))]
        st.rerun()
    return valid


def result_panel(output, summary):
    st.header("Kết quả phân tích")
    cols = st.columns(4)
    cols[0].metric("Frame phân tích", f"{summary['frames']:,}", border=True)
    cols[1].metric("Người chơi", len(summary["players"]), border=True)
    cols[2].metric("Frame thấy cầu", f"{summary['shuttle_detected']:,}", border=True)
    cols[3].metric("Tốc độ xử lý", f"{summary['processing_fps']:.1f} fps", border=True)
    for warning in summary["warnings"]:
        st.warning(warning)
    replay, movement, path, downloads = st.tabs(["Video", "Di chuyển", "Quỹ đạo", "Xuất dữ liệu"])
    with replay:
        samples = read_trajectory(str(output / "analysis.json"))
        segments = {}
        for row in samples:
            if row["rally"] is not None:
                segments.setdefault(row["rally"], row["timestamp"])
        jump = st.selectbox("Bắt đầu phát từ", [None, *segments],
                            format_func=lambda rally: "Đầu clip" if rally is None
                            else f"Đoạn rally {rally} · {segments[rally]:.2f} s",
                            key=f"replay-{output.name}")
        start_time = int(segments[jump]-summary["start_s"]) if jump is not None else 0
        st.video(str(output / "annotated.mp4"), start_time=start_time,
                 alt="Video trận đấu kèm tracking và sơ đồ sân đồng bộ.")
    with movement:
        if not summary["players"]:
            st.info("Cần hiệu chỉnh sân và nhận diện được người chơi để đo di chuyển.")
        else:
            mode = st.segmented_control("Loại heatmap", ["Theo thời gian", "Theo vị trí"],
                                        default="Theo thời gian")
            kind = "time" if mode == "Theo thời gian" else "position"
            for col, (player, stats) in zip(st.columns(len(summary["players"])), sorted(summary["players"].items(), key=lambda pair: int(pair[0]))):
                with col, st.container(border=True):
                    st.subheader(f"Player {player}")
                    distance = f"{stats['distance_m']:.2f} m" if stats["observed_s"] else "N/A"
                    st.metric("Quãng đường ước tính", distance)
                    mean = stats["mean_mps"]
                    peak = stats["peak_mps"]
                    st.write(f"Tốc độ trung bình **{mean:.2f} m/s**" if mean is not None else "Tốc độ trung bình **N/A**")
                    st.write(f"Tốc độ cực đại **{peak:.2f} m/s**" if peak is not None else "Tốc độ cực đại **N/A**")
                    st.write(f"Thời gian di chuyển **{stats['moving_s']:.1f} s**")
                    st.caption(f"Khoảng được quan sát liên tục {stats['observed_s']:.1f} s")
                    zones = stats["zone_share"]
                    if zones:
                        coverage = " · ".join(f"{name} {zones.get(zone, 0):.0%}"
                                              for zone, name in (("front","Trước"),("mid","Giữa"),("rear","Sau")))
                        st.caption(coverage)
                    st.image(str(output / f"heatmap_player_{player}_{kind}.png"),
                             alt=f"Vùng sân Player {player} sử dụng nhiều nhất.")
    with path:
        trajectory(output, summary)
    with downloads:
        artifacts = sorted(file for file in output.iterdir() if file.is_file())
        for file in artifacts:
            with file.open("rb") as data:
                st.download_button(file.name, data, file_name=file.name, key=f"download-{file.name}",
                                   on_click="ignore")


@st.cache_data(max_entries=4, show_spinner=False)
def read_trajectory(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))["shuttle"]


def trajectory(output, summary):
    samples = read_trajectory(str(output / "analysis.json"))
    rallies = sorted({point["rally"] for point in samples if point["rally"] is not None})
    if not rallies:
        st.info("Chưa có quan sát quả cầu.")
        return
    mode = st.segmented_control("Phạm vi quỹ đạo", ["Đoạn rally", "Đoạn đổi hướng"], default="Đoạn rally")
    rally = st.selectbox("Đoạn rally ước tính", rallies)
    rows = [row for row in samples if row["rally"] == rally]
    shots = sorted({row["shot"] for row in rows})
    if mode == "Đoạn đổi hướng":
        shot = st.selectbox("Đoạn quỹ đạo", shots)
        rows = [row for row in rows if row["shot"] == shot]
    paths = []
    for row in rows:
        if not paths or row["frame"] != paths[-1][-1]["frame"]+1 or row["shot"] != paths[-1][-1]["shot"]:
            paths.append([])
        paths[-1].append(row)
    st.caption("Tọa độ ảnh theo pixel. Đoạn rally được ước tính từ thời gian mất dấu.")
    st.echarts_chart(dict(
        tooltip={"trigger":"item"}, xAxis={"type":"value","name":"X (px)","min":0,"max":summary["width"]},
        yAxis={"type":"value","name":"Y (px)","min":0,"max":summary["height"],"inverse":True},
        series=[{"type":"line","showSymbol":len(part)<3,"data":[[r["x"],r["y"]] for r in part]}
                for part in paths]), alt="Vị trí cầu trên ảnh trong đoạn được chọn.")


st.title("Badminton Vision AI")
st.caption("Phân tích video cầu lông với skeleton, vị trí trên sân và quỹ đạo quả cầu.")
with st.sidebar:
    st.header("Thiết lập phân tích")
    input_mode = st.segmented_control("Nguồn video", ["Tải lên", "Video mẫu"], default="Tải lên")
    upload = st.file_uploader("Video MP4, AVI hoặc MOV", type=["mp4", "avi", "mov"]) if input_mode == "Tải lên" else None
    sample_dir = ROOT / "data/samples"
    samples = sorted(path for path in sample_dir.glob("*") if path.suffix.lower() in {".mp4",".avi",".mov"})
    sample = st.selectbox("Video mẫu", samples, format_func=lambda path: path.name) if input_mode == "Video mẫu" and samples else None
    if input_mode == "Video mẫu" and not samples:
        st.caption("Thêm video được phép sử dụng vào data/samples/.")
    mode = st.segmented_control("Thể thức", ["Đánh đơn", "Đánh đôi"], default="Đánh đơn")
    device = st.selectbox("Thiết bị", ["auto","cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
    court_mode = st.segmented_control("Hiệu chỉnh sân", ["Tự động","Thủ công"], default="Tự động")
    layer_names = dict(zip(LAYERS, ["Đường sân", "ID giao điểm", "Skeleton", "Quỹ đạo cầu", "Minimap", "Dấu di chuyển"]))
    layers = st.multiselect("Lớp hiển thị", LAYERS, default=[layer for layer in LAYERS if layer!="court_ids"],
                           format_func=layer_names.get)
    with st.expander("Cấu hình mô hình"):
        player_size = st.selectbox("Kích thước ảnh YOLO", [416, 512, 640, 768, 960], index=4)
        shuttle_gate = st.slider("Ngưỡng heatmap cầu", .25, .85, .50, .05)

source = None
if upload:
    digest = hashlib.sha256(upload.getbuffer()).hexdigest()[:14]
    source = work / digest / Path(upload.name).name
    source.parent.mkdir(exist_ok=True)
    if not source.exists():
        source.write_bytes(upload.getbuffer())
elif sample:
    source = sample
if source is None:
    with st.container(border=True):
        st.subheader("Chọn video để bắt đầu")
        st.write("Dùng clip quay góc cố định, thấy rõ đường sân và cả hai nửa sân.")
    st.stop()
if st.session_state.source != source:
    st.session_state.source = source
    st.session_state.result = None
    st.session_state.marks = {}
    st.session_state.click = None
try:
    video = Video(source)
except Exception as exc:
    st.error(f"Không đọc được video. {exc}")
    st.stop()
st.subheader(upload.name if upload else source.name)
st.caption(f"{video.width} × {video.height}  ·  {video.fps:.2f} fps  ·  {video.duration:.2f} s")
start, stop = 0., None
if video.duration > .25:
    start, stop = st.slider("Đoạn phân tích (giây)", 0., float(video.duration),
                            (0., float(video.duration)), step=.05)
start_token = f"{source.name}-{start}"
manual_valid = True
if court_mode == "Thủ công":
    if st.session_state.get("manual_frame") != start_token:
        st.session_state.marks = {}
        st.session_state.click = None
        st.session_state.manual_frame = start_token
    frame = next(video.frames(start, stop), None)
    manual_valid = frame is not None and points_editor(frame, start_token)
    if frame is None:
        st.warning("Đoạn này không có frame.")
if st.button("Bắt đầu phân tích", type="primary", disabled=not manual_valid or stop == start):
    config = settings()
    config.update(device=device, players_per_half=2 if mode == "Đánh đôi" else 1,
                  player_imgsz=player_size, shuttle_threshold=shuttle_gate)
    progress = st.progress(0., text="Đang chuẩn bị mô hình")
    output = Path(tempfile.mkdtemp(prefix="result_", dir=work))
    try:
        summary = run(source, output, config, start, stop,
                      dict(st.session_state.marks) if court_mode == "Thủ công" else None,
                      tuple(layers), lambda fraction, count: progress.progress(fraction, text=f"Đã xử lý {count} frame"))
    except Exception as exc:
        shutil.rmtree(output)
        progress.empty()
        st.error(f"Phân tích gián đoạn. {exc}")
    else:
        if st.session_state.result:
            shutil.rmtree(st.session_state.result[0])
        st.session_state.result = (output, summary)
        progress.empty()
if st.session_state.result:
    result_panel(*st.session_state.result)
