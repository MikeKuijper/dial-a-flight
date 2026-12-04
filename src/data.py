"""
Data generation for testing and validation.
"""

from . import *
import matplotlib.pyplot as plt
import numpy as np
from dataclasses import dataclass

# starting variables 
Flying_speed = 500 #km/h
Flying_cost_min = 1

@dataclass(frozen=True) # Dataclass for airports
class Airport:
    name: str; x: float; y: float; turnaround: int

# Dataclass for jets
@dataclass(frozen=True)
class Jet:
    id: int; Home_base: str; jet_begin: int; jet_end: int; 
    capacity: int; max_fly_time: int; max_wheigt: int; 

# Dataclass for requests
@dataclass(frozen=False)
class Request:
    id: int; origin: str; destination: str; earliest: int; 
    latest: int; passengers: int; weight: int

airports={
    'A': Airport('A', 0, 0, 25),
    'B': Airport('B', 15, 80, 20)
}

jets = [Jet(0, "A", 360, 1260, 4, 480, 1000)]

requests = [
    Request(0, "A", "B", 440, 600, 2, 400),
    Request(1, "B", "A", 200, 720, 1, 200),
]

flight_time = {}
flight_cost = {}
relocate_time = {}

for a in airports:
    for b in airports:
        if a == b:
            flight_time[a, b] = relocate_time[a, b] = 0
        else:
            A, B = airports[a], airports[b]
            ft = np.sqrt((B.x - A.x)**2 + (B.y - A.y)**2) / Flying_speed * 60
            flight_time[a, b] = ft
            relocate_time[a, b] = ft + B.turnaround
        flight_cost[a, b] = Flying_cost_min * flight_time[a, b]

# Plot the data

# Extract x, y coördinates
x = [ap.x for ap in airports.values()]
y = [ap.y for ap in airports.values()]

plt.scatter(x, y, color='red', s=30)

for ap in airports.values():
    plt.annotate(ap.name, (ap.x, ap.y), textcoords="offset points", xytext=(5, 5))

plt.grid(True)
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.title('Airports on map')
plt.show()

# Time discritization 
