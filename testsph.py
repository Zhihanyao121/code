"""Test CSV -> Particle -> one SPH step -> reset -> results CSV."""
import csv
import numpy as np
from data_loader import load_initial_data
from simulation import CrowdSimulation

people = load_initial_data("sample_crowd.csv", time=0.0)
sim = CrowdSimulation(width=20, height=20, number_of_particles=len(people))
sim.initialize_from_data(people)

print("Loaded", len(sim.particles), "particles")
assert len(sim.particles) == len(people)
for p, original in zip(sim.particles, people):
    assert p.source_id == original["id"]
    np.testing.assert_allclose(p.position, original["position"])
    np.testing.assert_allclose(p.velocity, original["velocity"])
    print("ID", p.source_id, "position", p.position, "velocity", p.velocity)

sim.step(0.01)
print("After step: t =", sim.elapsed_time)

with open("simulation_output.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["time", "id", "x", "y", "vx", "vy", "density"])
    for p in sim.particles:
        writer.writerow([sim.elapsed_time, p.source_id,
                         p.position[0], p.position[1],
                         p.velocity[0], p.velocity[1], p.density])
print("Saved simulation_output.csv")

sim.reset()
for p, original in zip(sim.particles, people):
    np.testing.assert_allclose(p.position, original["position"])
print("Reset preserved CSV initial positions: OK")
