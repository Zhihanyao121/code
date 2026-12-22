
import csv
import numpy as np
from collections import defaultdict


def load_data(filename):
    people = defaultdict(list)

    with open(filename, "r", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            people[row["id"]].append({
                "frame": int(row["frame"]),
                "time": float(row["time"]),
                "position": np.array([
                    float(row["x"]), float(row["y"])
                ])
            })

    for track in people.values():
        track.sort(key=lambda p: p["frame"])

    return people


def analyze_agents(people, radius=30):
    # Group people by frame
    frames = defaultdict(list)

    for person_id, track in people.items():
        for p in track:
            frames[p["frame"]].append((person_id, p))

    # Choose the frame containing the most people
    frame = max(frames, key=lambda f: len(frames[f]))
    current = frames[frame]

    print("\nAgent Analysis - Frame", frame)

    for person_id, person in current[:10]:
        neighbors = 0

        for other_id, other in current:
            if person_id == other_id:
                continue

            distance = np.linalg.norm(
                person["position"] - other["position"]
            )

            if distance < radius:
                neighbors += 1

        print(
            f"Person {person_id}: "
            f"Nearby people = {neighbors}"
        )


def predict_next_frame(people):
    errors = []

    with open("prediction_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "frame",
            "predicted_x", "predicted_y",
            "actual_x", "actual_y", "error"
        ])

        for person_id, track in people.items():
            for i in range(1, len(track) - 1):
                prev = track[i - 1]
                current = track[i]
                actual = track[i + 1]

                # Require three consecutive frames
                if not (
                    prev["frame"] + 1 == current["frame"]
                    and current["frame"] + 1 == actual["frame"]
                ):
                    continue

                dt = current["time"] - prev["time"]
                future_dt = actual["time"] - current["time"]

                if dt <= 0 or future_dt <= 0:
                    continue

                # Estimate velocity from past observations
                velocity = (
                    current["position"] - prev["position"]
                ) / dt

                # Constant velocity prediction
                predicted = (
                    current["position"] + velocity * future_dt
                )

                error = np.linalg.norm(
                    predicted - actual["position"]
                )

                errors.append(error)

                writer.writerow([
                    person_id,
                    current["frame"],
                    predicted[0], predicted[1],
                    actual["position"][0],
                    actual["position"][1],
                    error
                ])

    if errors:
        print("\nPrediction Results")
        print("Number of predictions:", len(errors))
        print("Mean error (pixels):", np.mean(errors))

    print("Saved prediction_results.csv")


if __name__ == "__main__":
    people = load_data("crowdflow_agents.csv")

    print("Total tracked people:", len(people))

    analyze_agents(people)
    predict_next_frame(people)
