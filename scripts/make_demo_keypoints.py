"""Write synthetic pose tracks for a smoke test of the recovered notebooks."""

import csv
import math
import random
from pathlib import Path

FPS = 30
POSE = {
    5: (90, 45), 6: (110, 45),
    7: (82, 64), 8: (118, 64),
    9: (77, 82), 10: (123, 82),
    11: (93, 84), 12: (107, 84),
    13: (91, 112), 14: (109, 112),
    15: (85, 140), 16: (115, 140),
}


def main():
    rng = random.Random(42)
    out_path = Path(__file__).resolve().parents[1] / "proj_files" / "fit3d_keypoints_framewise.csv"
    columns = ["clip_id", "video_role", "frame", "fps_meta", "mean_kp_conf"]
    columns += [f"kp{joint}_{axis}" for joint in POSE for axis in ("x", "y")]

    with out_path.open("x", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for clip in range(120):
            amplitude = {joint: rng.uniform(0.4, 10.0) for joint in POSE}
            phase = {joint: rng.uniform(0, math.tau) for joint in POSE}
            for frame in range(24):
                time = frame / FPS
                row = {
                    "clip_id": f"synthetic-{clip:03}",
                    "video_role": "source",
                    "frame": frame,
                    "fps_meta": FPS,
                    "mean_kp_conf": 1.0,
                }
                for joint, (x, y) in POSE.items():
                    wave = math.tau * time + phase[joint]
                    row[f"kp{joint}_x"] = x + amplitude[joint] * math.sin(wave)
                    row[f"kp{joint}_y"] = y + 0.5 * amplitude[joint] * math.cos(wave)
                writer.writerow(row)

    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
