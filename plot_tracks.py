
import csv
import matplotlib.pyplot as plt
from collections import defaultdict

tracks = defaultdict(list)

with open("crowdflow_agents.csv", "r") as f:
    reader = csv.DictReader(f)

    for row in reader:
        tracks[row["id"]].append((
            int(row["frame"]),
            float(row["x"]),
            float(row["y"])
        ))

plt.figure(figsize=(10, 6))

for person_id, points in list(tracks.items())[:50]:
    points.sort()

    x = [p[1] for p in points]
    y = [p[2] for p in points]

    plt.plot(x, y, linewidth=1)

plt.gca().invert_yaxis()
plt.axis("equal")
plt.xlabel("X (pixels)")
plt.ylabel("Y (pixels)")
plt.title("CrowdFlow Person Trajectories")
plt.tight_layout()
plt.savefig("crowdflow_tracks.png", dpi=200)
plt.show()
