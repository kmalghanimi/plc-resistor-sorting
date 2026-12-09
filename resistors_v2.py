"""Train or test the three-class resistor classifier from the conveyor photos."""

import argparse
from collections import defaultdict
import csv
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

import joblib
import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ("15 ohm", "2k ohm", "Reject")
TEST_GROUPS = ("15 ohm", "2k ohm", "35k ohm", "36k ohm", "68 ohm", "reject")
TRAIN_GROUPS = {"15 ohm": 24, "2k ohm": 24, "36k ohm": 12, "68 ohm": 12}


def load_photos(zip_path):
    groups = defaultdict(list)
    with ZipFile(zip_path) as archive:
        for name in sorted(archive.namelist()):
            path = PurePosixPath(name)
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            group = path.parent.name.lower()
            with Image.open(BytesIO(archive.read(name))) as photo:
                if photo.size != (1280, 720):
                    raise ValueError(f"{name}: expected 1280x720, got {photo.size}")
                groups[group].append((name, np.asarray(photo.convert("RGB"))))
    return groups


def expected_class(group):
    return group if group in CLASSES[:2] else "Reject"


def largest_body_points(mask, dilation):
    """Regroup nearby body regions separated by a dark band."""
    if not mask.any():
        return np.empty((0, 2), dtype=int)
    components, _ = ndimage.label(ndimage.binary_dilation(mask, iterations=dilation))
    sizes = np.bincount(components[mask])
    sizes[0] = 0
    y, x = np.where(mask & (components == sizes.argmax()))
    return np.column_stack((x, y))


def sample_body(roi, points, minimum_points):
    if len(points) < minimum_points:
        return None
    center = points.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(points.T))
    axis, normal = axes[:, 1], axes[:, 0]
    start, end = np.quantile((points - center) @ axis, [.01, .99])
    if not 30 < end - start < 175:
        return None

    along = np.linspace(start, end, 48)
    across = np.arange(-5, 6)
    grid = center + along[:, None, None] * axis + across[None, :, None] * normal
    xx, yy = np.rint(grid).astype(int).transpose(2, 0, 1)
    if xx.min() < 0 or yy.min() < 0 or xx.max() >= roi.shape[1] or yy.max() >= roi.shape[0]:
        return None
    return np.median(roi[yy, xx], axis=1) / 255


def color_profile(image, background):
    roi = image[:, 315:1120, :].astype(np.float32)
    difference = np.max(np.abs(roi - background), axis=2)
    # Wires cover less area in a neighborhood than a resistor body.
    density = ndimage.uniform_filter((difference > 32).astype(np.float32), size=13)
    points = largest_body_points(density > .64, dilation=6)
    profile = sample_body(roi, points, minimum_points=180)
    if profile is not None:
        return profile

    # Use the original body-color cue if foreground density is too low.
    red, green, blue = np.moveaxis(roi, -1, 0)
    colored = (red > green * 1.06) & (green > blue * 1.15) & (red > 62)
    points = largest_body_points(colored & (difference > 35), dilation=4)
    return sample_body(roi, points, minimum_points=100)


def encode_colors(profile):
    red, green, blue = profile.T
    channels = np.column_stack((red - green, green - blue, np.max(profile, axis=1)))
    bin_edges = (
        (-1, -.1, -.04, 0, .04, .10, .20, .35, 1.01),
        (-1, 0, .03, .07, .12, .18, .25, .35, 1.01),
        (0, .10, .17, .26, .37, .49, .62, .77, 1.01),
    )
    # Histograms capture band colors, and region averages preserve their order.
    histograms = np.concatenate([
        np.histogram(channel, bins=bins)[0] / len(profile)
        for channel, bins in zip(channels.T, bin_edges)
    ])
    ordered = np.stack([region.mean(axis=0) for region in np.array_split(channels, 12)])
    return np.concatenate((histograms, ordered.ravel()))


def profile_features(profile, shifts=(0,)):
    positions = np.arange(len(profile))
    return [
        encode_colors(direction[np.clip(positions + shift, 0, len(profile) - 1)])
        for direction in (profile, profile[::-1])
        for shift in shifts
    ]


def train(zip_path, model_path):
    groups = load_photos(zip_path)
    counts = {group: len(photos) for group, photos in groups.items()}
    if counts != TRAIN_GROUPS:
        raise ValueError(f"Use the original 72-photo archive. Found: {counts}")

    # Reproduce the original split. Leave the final third of each folder out.
    train_photos = [
        (group, image)
        for group, photos in groups.items()
        for _, image in photos[: len(photos) * 2 // 3]
    ]
    background = np.median(
        np.stack([image[:, 315:1120, :] for _, image in train_photos]), axis=0
    ).astype(np.float32)
    profiles, labels = [], []
    used_photos = 0
    for group, image in train_photos:
        profile = color_profile(image, background)
        if profile is not None:
            # Small shifts make the fitted model less sensitive to ring position.
            features = profile_features(profile, shifts=(-4, -2, 0, 2, 4))
            profiles.extend(features)
            labels.extend([expected_class(group)] * len(features))
            used_photos += 1

    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500))
    classifier.fit(profiles, labels)
    joblib.dump({"version": 2, "background": background, "classifier": classifier}, model_path, compress=3)
    print(f"Training photos used: {used_photos}/{len(train_photos)}")
    print(f"Model saved: {model_path}")


def test(zip_path, model_path, report_path):
    groups = load_photos(zip_path)
    if not groups or set(groups) - set(TEST_GROUPS):
        raise ValueError(f"Expected labeled test folders, found: {list(groups)}")

    model = joblib.load(model_path)
    if model.get("version") != 2:
        raise ValueError("This script needs a V2 model. Run its train command first.")
    classifier = model["classifier"]
    rows = []
    for group, photos in groups.items():
        for name, image in photos:
            profile = color_profile(image, model["background"])
            prediction = "Reject"
            if profile is not None:
                probabilities = classifier.predict_proba(profile_features(profile)).mean(axis=0)
                prediction = classifier.classes_[probabilities.argmax()]
            rows.append((name, group, expected_class(group), prediction, profile is not None))

    with report_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(("file", "folder", "expected", "predicted", "body_located"))
        writer.writerows(rows)

    truth = [row[2] for row in rows]
    predictions = [row[3] for row in rows]
    correct = sum(actual == predicted for actual, predicted in zip(truth, predictions))
    print(f"Correct: {correct}/{len(rows)} ({correct / len(rows):.1%})")
    for group in groups:
        group_rows = [row for row in rows if row[1] == group]
        group_correct = sum(row[2] == row[3] for row in group_rows)
        print(f"  {group}: {group_correct}/{len(group_rows)}")
    print("Confusion matrix (rows: expected, columns: predicted)")
    print("Order:", ", ".join(CLASSES))
    print(confusion_matrix(truth, predictions, labels=CLASSES))
    print(f"Per-image results: {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "test"):
        command = commands.add_parser(name)
        command.add_argument("photos", type=Path, help="ZIP with labeled photos")
        command.add_argument("--model", type=Path, default=Path("resistor_model_v2.joblib"))
        if name == "test":
            command.add_argument("--report", type=Path, default=Path("test_results_v2.csv"))
    args = parser.parse_args()
    try:
        if args.command == "train":
            train(args.photos, args.model)
        else:
            test(args.photos, args.model, args.report)
    except (OSError, BadZipFile, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
