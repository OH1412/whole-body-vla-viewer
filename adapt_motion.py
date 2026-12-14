"""Convert a named-column CSV to a trusted local motion for the PHUMA player."""
import argparse
import csv
from io import BytesIO
from pathlib import Path

import numpy as np

from player import Clip, JOINTS, load_motion


BASE = ("x", "y", "z", "qx", "qy", "qz", "qw")


def write_demo(path, robot, fps):
    """Create a synthetic waist motion without any recordings."""
    names = JOINTS[robot]
    waist = "waist_yaw_joint" if robot == "g1" else "torso_joint"
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(BASE + names)
        for t in np.arange(max(1, round(3*fps))) / fps:
            angles = [0.] * len(names)
            angles[names.index(waist)] = .35 * np.sin(2*np.pi*t/3)
            writer.writerow([0, 0, .8 if robot == "g1" else 1., 0, 0, 0, 1] + angles)


def convert(source, output, robot, fps, degrees=False):
    names = JOINTS[robot]
    columns = BASE + names
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(header) != len(set(header)):
            raise ValueError("Duplicate column names")
        missing = [name for name in columns if name not in header]
        if missing:
            raise ValueError("Missing columns: " + ", ".join(missing))
        rows = []
        for row in reader:
            try:
                rows.append([float(row[key]) for key in columns])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid value on CSV line {reader.line_num}") from exc
    if not rows:
        raise ValueError("No frames in CSV")
    matrix = np.asarray(rows)
    dof = matrix[:, 7:]
    payload = dict(root_trans=matrix[:, :3], root_ori=matrix[:, 3:7],
                   dof_pos=np.deg2rad(dof) if degrees else dof, fps=fps)
    # Apply the same shape, finite-value and quaternion checks as playback.
    data = BytesIO()
    np.save(data, payload)
    data.seek(0)
    dest = output / robot / "custom" / (source.stem + ".npy")
    load_motion(data, Clip(str(dest), robot, "custom", source.stem))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        stream.write(data.getbuffer())
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Input CSV, or a new file when using --demo")
    parser.add_argument("--output", type=Path, required=True, help="Root passed to play.sh --data")
    parser.add_argument("--robot", choices=JOINTS, default="g1")
    parser.add_argument("--fps", type=float, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--degrees", action="store_true", help="Convert joint angles from degrees")
    mode.add_argument("--demo", action="store_true", help="Generate a new synthetic example CSV first")
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be finite and positive")
    try:
        if args.demo:
            write_demo(args.csv, args.robot, args.fps)
        print(convert(args.csv, args.output, args.robot, args.fps, args.degrees))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
