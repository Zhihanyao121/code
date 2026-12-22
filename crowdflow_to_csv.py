
import csv
import pickle
import numpy as np


def convert_crowdflow(input_file, output_file, fps=25):
    # Only load trusted CrowdFlow dataset files.
    with open(input_file, "rb") as f:
        data = pickle.load(f)

    starts = data["GT_StartPoints"]
    trajectories = data["GT_Trajectories"]

    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "time", "id", "x", "y", "vx", "vy", "frame"
        ])

        count = 0

        for person_id, track in enumerate(trajectories):
            start_frame = int(starts[person_id][0])
            end_frame = int(starts[person_id][1])

            points = np.asarray(track, dtype=float)

            if points.ndim != 2 or points.shape[1] != 2:
                continue

            if len(points) != end_frame - start_frame + 1:
                raise ValueError("Unexpected trajectory length")

            # CrowdFlow stores [row, column] = [y, x]
            positions = points[:, [1, 0]]

            for i, pos in enumerate(positions):
                if not np.all(np.isfinite(pos)):
                    continue

                if len(positions) == 1:
                    velocity = np.zeros(2)
                elif i == 0:
                    velocity = (positions[1] - positions[0]) * fps
                elif i == len(positions) - 1:
                    velocity = (positions[i] - positions[i-1]) * fps
                else:
                    velocity = (
                        positions[i+1] - positions[i-1]
                    ) * fps / 2

                frame = start_frame + i

                writer.writerow([
                    frame / fps,
                    person_id,
                    pos[0],
                    pos[1],
                    velocity[0],
                    velocity[1],
                    frame
                ])

                count += 1

    print("Converted observations:", count)
    print("Saved:", output_file)
    print("Units: pixels and pixels/second")


if __name__ == "__main__":
    convert_crowdflow(
        "TUBCrowdFlow/TUBCrowdFlow/gt_trajectories/IM01/PersonTracks.pb",
        "crowdflow_agents.csv"
    )
