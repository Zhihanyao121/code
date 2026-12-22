
from data_loader import load_initial_data

people = load_initial_data("sample_crowd.csv")

print("Total people:", len(people))

for person in people:
    print(
        "ID:", person["id"],
        "Position:", person["position"],
        "Velocity:", person["velocity"]
    )
