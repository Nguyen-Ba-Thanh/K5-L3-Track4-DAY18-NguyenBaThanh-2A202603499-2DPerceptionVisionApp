"""Train and evaluate a court-calibration quality model on synthetic camera groups."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.geometry import CORNERS, WORLD, calibrate, project
from src.quality import MODEL, features, score
from src.visuals import draw_court

SHAPE = (360, 640, 3)
# Each camera group owns one seed and a distinct family of yaw and zoom settings.
GROUPS = {"train": (11, 12, 13, 14, 15, 16, 17, 18),
          "val": (31, 32, 33), "test": (51, 52, 53)}


def examples(split: str):
    for group in GROUPS[split]:
        rng = np.random.default_rng(group)
        center = rng.uniform(274, 366)
        yaw = rng.uniform(-70, 70)
        near = rng.uniform(180, 263)
        far = rng.uniform(74, 146)
        for index in range(4 if split == "test" else 45):
            corners = np.float32([(center+yaw-far, 63), (center+yaw+far, 73),
                                  (center+near, 322), (center-near, 305)])
            corners += rng.normal(0, 9, (4, 2)).astype(np.float32)
            truth = cv2.getPerspectiveTransform(CORNERS, corners)
            count = int(rng.integers(5, 31))
            ids = rng.choice(30, count, replace=False)
            noise = rng.uniform(.1, 3.1)
            drift = rng.uniform(0, 14) if index % 2 else rng.uniform(0, 4)
            points = project(truth, WORLD[ids])
            observed = points + rng.normal(0, noise, points.shape)
            observed[:, 0] += drift*((WORLD[ids, 1]-6.7)/6.7 + .4)
            if index % 3 == 0:
                observed[-1] += rng.normal(0, 28, 2)
            try:
                fit = calibrate(WORLD[ids], observed, SHAPE, "synthetic")
            except (ValueError, cv2.error, np.linalg.LinAlgError):
                if split == "test":
                    yield group, index, None, 0, None, corners, observed
                continue
            true_positions = project(truth, WORLD)
            displacement = np.linalg.norm(project(fit.to_world, true_positions)-WORLD, axis=1)
            error = float(np.sqrt(np.mean(displacement**2)))
            yield group, index, features(fit, SHAPE), int(error <= .20), fit, corners, observed


def fit_model(rows):
    x = np.array([row[2] for row in rows])
    y = np.array([row[3] for row in rows])
    mean, scale = x.mean(0), x.std(0) + 1e-8
    x = (x-mean)/scale
    weights = np.zeros(x.shape[1])
    bias = 0.
    history = []
    for epoch in range(301):
        logits = x@weights+bias
        probability = 1/(1+np.exp(-np.clip(logits,-50,50)))
        residual = probability-y
        weights -= .12*(x.T@residual/len(y) + .015*weights)
        bias -= .12*residual.mean()
        history.append((epoch, float(np.mean(np.logaddexp(0, logits)-y*logits))))
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=weights.tolist(), bias=bias), history


def metric(actual, predicted):
    tp = sum(a and p for a,p in zip(actual,predicted))
    fp = sum(not a and p for a,p in zip(actual,predicted))
    fn = sum(a and not p for a,p in zip(actual,predicted))
    return dict(accuracy=sum(a == p for a,p in zip(actual,predicted))/len(actual),
                precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn), tp=tp, fp=fp, fn=fn)


def train():
    training, validation = list(examples("train")), list(examples("val"))
    model, history = fit_model(training)
    values = [score(model, row[2]) for row in validation]
    labels = [row[3] for row in validation]
    model["threshold"] = max(np.linspace(.25,.85,25),
                             key=lambda t: metric(labels,[v>=t for v in values])["f1"])
    model["groups"] = {"train": GROUPS["train"], "val": GROUPS["val"]}
    model["counts"] = {"train_fits": len(training), "val_fits": len(validation)}
    MODEL.write_text(json.dumps(model, indent=2), encoding="utf-8")
    with Path("docs/train-log.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch","train_binary_crossentropy"))
        writer.writerows(history)
    print(json.dumps(model, indent=2))


def evaluate():
    model = json.loads(MODEL.read_text())
    actual, predicted = [], []
    output = Path("docs/quality-test")
    output.mkdir(exist_ok=True)
    details = []
    thumbnails = []
    for group,index,vector,ground_truth,fit,corners,observed in examples("test"):
        probability = score(model, vector) if vector is not None else None
        prediction = probability is not None and probability >= model["threshold"]
        actual.append(ground_truth)
        predicted.append(prediction)
        image = np.full(SHAPE, (36,55,35), np.uint8)
        cv2.polylines(image, [np.rint(corners).astype(np.int32)],True,(100,220,115),2)
        if fit is not None:
            draw_court(image,fit)
        for point in observed:
            cv2.circle(image, tuple(np.rint(point).astype(int)), 3, (90,135,255), -1)
        cv2.putText(image, f"Camera {group} / {index}  label={ground_truth}  prediction={int(prediction)}",
                    (12,24), cv2.FONT_HERSHEY_SIMPLEX, .58,(255,255,255),1,cv2.LINE_AA)
        thumbnails.append(cv2.resize(image, (416, 234), interpolation=cv2.INTER_AREA))
        if prediction != ground_truth:
            cv2.imwrite(str(output/f"error_{group}_{index}.png"),image)
        details.append(dict(camera=group, frame=index, label=ground_truth,
                            prediction=int(prediction), probability=probability))
    rows = [np.hstack(thumbnails[index:index+4]) for index in range(0,len(thumbnails),4)]
    cv2.imwrite(str(output/"test-overview.png"), np.vstack(rows))
    result = dict(synthetic_only=True, samples=len(actual), groups=GROUPS["test"],
                  threshold=model["threshold"], **metric(actual,predicted), examples=details)
    content = json.dumps(result, indent=2)
    Path("docs/test-metrics.txt").write_text(content+"\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "test"])
    if parser.parse_args().stage == "train":
        train()
    else:
        evaluate()
