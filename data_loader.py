import csv
from pathlib import Path
import numpy as np


def load_initial_data(filename, time=0.0, tolerance=1e-6):
    people = []
    seen = set()
    with Path(filename).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"time", "id", "x", "y", "vx", "vy"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            if abs(float(row["time"]) - time) > tolerance:
                continue
            person_id = row["id"].strip()
            if not person_id or person_id in seen:
                raise ValueError(f"Empty or duplicated ID: {person_id!r}")
            seen.add(person_id)
            position = np.array([float(row["x"]), float(row["y"])])
            velocity = np.array([float(row["vx"]), float(row["vy"])])
            if not np.all(np.isfinite(position)) or not np.all(np.isfinite(velocity)):
                raise ValueError(f"Invalid value for {person_id}")
            people.append({"id": person_id, "position": position, "velocity": velocity})
    if not people:
        raise ValueError(f"No pedestrians found at t={time}")
    return people
