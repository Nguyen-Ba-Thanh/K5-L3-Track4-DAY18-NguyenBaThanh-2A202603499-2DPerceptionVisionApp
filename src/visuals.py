"""Video overlays, top-down views and duration-weighted heatmaps."""
import cv2
import numpy as np

from src.geometry import LENGTH, LINES, NET, POINTS, WIDTH, project

COLORS = [(70, 215, 255), (255, 165, 100), (130, 225, 140), (230, 140, 240)]
BONES = [(5,6), (5,7), (7,9), (6,8), (8,10), (5,11), (6,12), (11,12),
         (11,13), (13,15), (12,14), (14,16)]


def pixel(point) -> tuple:
    return tuple(map(int, np.rint(point)))


def label(image, text, point, color=(255,255,255)):
    cv2.putText(image, text, point, cv2.FONT_HERSHEY_SIMPLEX, .51, (10,10,10), 4, cv2.LINE_AA)
    cv2.putText(image, text, point, cv2.FONT_HERSHEY_SIMPLEX, .51, color, 1, cv2.LINE_AA)


def blur_faces(image, people):
    for person in people:
        x1, y1, x2, y2 = person.box
        width, height = x2-x1, y2-y1
        heads = person.joints[:5]
        short = heads[heads[:, 2] > .35, :2]
        if len(short):
            cx, cy = short.mean(axis=0)
            left, right = cx-.27*width, cx+.27*width
            top, bottom = cy-.14*height, cy+.14*height
        else:
            left, right, top, bottom = x1, x2, y1, y1+.25*height
        x0, x = np.clip([int(left), int(right)], 0, image.shape[1])
        y0, y = np.clip([int(top), int(bottom)], 0, image.shape[0])
        if x > x0 and y > y0:
            roi = image[y0:y, x0:x]
            roi[:] = cv2.resize(cv2.resize(roi, (3, 3)), (x-x0, y-y0),
                                interpolation=cv2.INTER_NEAREST)


def draw_court(image, calibration, ids=False):
    for line in LINES:
        a, b = project(calibration.to_image, line)
        cv2.line(image, pixel(a), pixel(b), (140, 235, 235), 1, cv2.LINE_AA)
    if ids:
        for index, point in enumerate(project(calibration.to_image, list(POINTS.values()))):
            cv2.circle(image, pixel(point), 2, (140,235,235), -1)
            label(image, str(index), pixel(point))


def draw_player(image, slot, person, threshold, skeleton):
    color = COLORS[slot-1]
    x1, y1, x2, y2 = map(int, person.box)
    cv2.rectangle(image, (x1,y1), (x2,y2), color, 2)
    label(image, f"Player {slot}", (x1,max(16,y1-5)), color)
    if skeleton:
        for a,b in BONES:
            first, second = person.joints[a], person.joints[b]
            if min(first[2],second[2]) >= threshold:
                cv2.line(image, pixel(first[:2]), pixel(second[:2]), color, 2, cv2.LINE_AA)
        for x,y,conf in person.joints[5:]:
            if conf >= threshold:
                cv2.circle(image, pixel((x,y)), 3, color, -1, cv2.LINE_AA)


def draw_shuttle(image, nodes, seconds):
    if not nodes:
        return
    now = nodes[-1][0]
    for previous, current in zip(nodes, list(nodes)[1:]):
        if previous[1] is None or current[1] is None or previous[2:] != current[2:]:
            continue
        age = max(.25, 1-(now-current[0])/seconds)
        color = (int(80*age), int(240*age), int(255*age))
        cv2.arrowedLine(image, pixel(previous[1]), pixel(current[1]), color, 2,
                        cv2.LINE_AA, tipLength=.24)
    if nodes[-1][1] is not None:
        cv2.circle(image, pixel(nodes[-1][1]), 6, (70,240,255), 2, cv2.LINE_AA)


def minimap_point(point, scale):
    return pixel(np.array(point)*scale + 14)


def court_map(scale=19):
    image = np.full((round(LENGTH*scale)+29, round(WIDTH*scale)+29, 3), (31,44,27), np.uint8)
    for a,b in LINES:
        color = (85, 210, 220) if a[1] == b[1] == NET else (190,225,196)
        cv2.line(image, minimap_point(a,scale), minimap_point(b,scale), color, 1, cv2.LINE_AA)
    return image


def draw_minimap(image, movements, active, trails):
    scale = max(5, min(19, int((image.shape[0]-40)/LENGTH), int(image.shape[1]*.20/WIDTH)))
    inset = court_map(scale)
    for slot in active:
        color = COLORS[slot-1]
        points = [minimap_point(point,scale) for point in movements[slot].trail]
        if trails and len(points)>1:
            cv2.polylines(inset,[np.asarray(points,np.int32)],False,color,1,cv2.LINE_AA)
            cv2.arrowedLine(inset, points[-2], points[-1], color, 2, tipLength=.4)
        cv2.circle(inset, points[-1], 6, color, -1)
        label(inset, str(slot), tuple(np.array(points[-1])+[8,4]), color)
    h,w = inset.shape[:2]
    if h+12 < image.shape[0] and w+12 < image.shape[1]:
        image[6:h+6, -w-6:-6] = inset


def heatmap(samples, time_based=True):
    scale = 24
    base = court_map(scale)
    density = np.zeros(base.shape[:2], np.float32)
    for x,y,dt in samples:
        ix,iy = minimap_point((x,y),scale)
        if 0 <= iy < density.shape[0] and 0 <= ix < density.shape[1]:
            density[iy,ix] += dt if time_based else 1
    density = cv2.GaussianBlur(density, (0,0), 7)
    if density.max() > 0:
        density /= density.max()
    colors = cv2.applyColorMap((density*255).astype(np.uint8), cv2.COLORMAP_TURBO)
    alpha = density[..., None]*.88
    return (base*(1-alpha)+colors*alpha).astype(np.uint8)
