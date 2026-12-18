import matplotlib.pyplot as plt
import numpy as np
from dataclasses import dataclass
import math
import random
import string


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
    capacity: int; max_fly_time: int; max_weight: int; 

# Dataclass for requestsc
@dataclass(frozen=False)
class Request:
    id: int; origin: str; destination: str; earliest: int; 
    latest: int; passengers: int; weight: int

# test with hardcoded data
# airports={
#     'A': Airport('A', 0, 0, 25),
#     'B': Airport('B', 15, 80, 20)
# }

# jets = [Jet(0, "A", 360, 1260, 4, 480, 1000)]

# requests = [
#     Request(0, "A", "B", 440, 600, 2, 400),
#     Request(1, "B", "A", 200, 720, 1, 200),
# ]

#Setup number of planes, airports and requests

N_jets = int(input("Number of jets:"))
N_airports = int(input("Number of airports:"))
N_requests = int(input("Number of requests:"))


random.seed(42)

names = list(string.ascii_uppercase[:N_airports])
# Airports
airports = {}
for name in names:
    x, y = random.sample(range(0, 500), 2)       # position in km
    turnaround = random.randint(15, 30)          # minutes
    airports[name] = Airport(name, x, y, turnaround)

jets = []
for i in range(N_jets):
    capacity = random.randint(3, 5)
    max_fly_time = random.randint(200, 650)
    max_weight = random.randint(800, 1500)
    home_base = random.choice(names)
    duty = random.randint(240, 840)                # works 4 to 14 hours
    jet_begin = random.randint(0, 1440 - duty)     # start anywhere it still fits
    jet_end = jet_begin + duty  
    jets.append(Jet(i, home_base, jet_begin, jet_end, capacity, max_fly_time, max_weight))

requests = []
for i in range(N_requests):     
    origin, destination = random.sample(names, 2)
    passengers = random.randint(1, 5)
    earliest, latest = sorted(random.sample(range(1440), 2))
    weight = passengers * random.randint(80, 120)
    requests.append(Request(i, origin, destination, earliest, latest, passengers, weight))

flight_time = {}
flight_cost = {}
relocate_time = {}

for a in airports:
    for b in airports:
        if a == b:
            flight_time[a, b] = relocate_time[a, b] = 0
        else:
            A, B = airports[a], airports[b]
            ft = math.ceil(np.sqrt((B.x - A.x)**2 + (B.y - A.y)**2) / Flying_speed * 60)
            flight_time[a, b] = ft
            relocate_time[a, b] = ft + B.turnaround
        flight_cost[a, b] = Flying_cost_min * flight_time[a, b]

# Time discritization 

dt = 5  

# Time grid
t_base = np.arange(0, 1440 + dt , dt)

# Earliest time function
def earliest_pickup(jet, r):
    arrive = jet.jet_begin + relocate_time[jet.Home_base, r.origin]
    return max(r.earliest, arrive)


# Check if request is possible 
def request_possible(jet, r):
    # passenger constraints   
    if r.passengers > jet.capacity or r.weight > jet.max_weight:
        return False
    # check if time is possible
    t = earliest_pickup(jet, r)
    if t + flight_time[r.origin, r.destination] > r.latest:
        return False

    back_home = t + relocate_time[r.origin, r.destination] + flight_time[r.destination, jet.Home_base]
    return back_home <= jet.jet_end
    

# Make T[jet, airport] consists of the allowed takeoff times
# and special cases
T = {}

for jet in jets:
    for a in airports:

        # regular grid limited to jet earliest and latest times
        mask = (t_base >= jet.jet_begin) & (t_base <= jet.jet_end)
        times = set(t_base[mask])

        # jet begin and jet and must be in the grid
        if a == jet.Home_base:
            times |= {jet.jet_begin, jet.jet_end}

        # special instants: earliest pickup of every request leaving from a
        for r in requests:
            if r.origin == a and request_possible(jet, r):
                times.add(earliest_pickup(jet, r))

        T[jet.id, a] = np.array(sorted(times), dtype=int)


# Round up round down
def round_up(t, jet_id, a):
    grid = T[jet_id, a]
    i = np.searchsorted(grid, t, side="left")
    return int(grid[i]) if i < len(grid) else None

def round_down(t, jet_id, a):
    """Largest allowed takeoff time <= t (None if there isn't one)."""
    grid = T[jet_id, a]
    i = np.searchsorted(grid, t, side="right") - 1
    return int(grid[i]) if i >= 0 else None

def hhmm(t):
    """Turn minutes into a clock time, e.g. 440 -> '07:20'."""
    return f"{t // 60:02d}:{t % 60:02d}"

# Check Check and plot the data

def plot_airports():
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

def print_data():
        for jet in jets:
            print(f"\n=== Jet {jet.id} (home {jet.Home_base}, works {hhmm(jet.jet_begin)}-{hhmm(jet.jet_end)}) ===")

            for a in airports:
                grid = T[jet.id, a]

                # collect the special times and the reason each one is there
                special = {}
                if a == jet.Home_base:
                    special[jet.jet_begin] = "jet_begin"
                    special[jet.jet_end] = "jet_end"
                for r in requests:
                    if r.origin == a and request_possible(jet, r):
                        special[earliest_pickup(jet, r)] = f"pickup request {r.id}"

                print(f"\nAirport {a}: {len(grid)} allowed takeoff times")
                print("  first 10:", [hhmm(t) for t in grid[:10]])
                print("  special times:")
                for t, why in sorted(special.items()):
                    print(f"    {t:4d} min ({hhmm(t)})  <- {why}")

# Only when running data.py directly, not on import
if __name__ == '__main__':

    
    for jet in jets:
        print(f"\n=== Jet {jet.id} (home {jet.Home_base}, works {hhmm(jet.jet_begin)}-{hhmm(jet.jet_end)}) ===")

        for a in airports:
            grid = T[jet.id, a]

            # collect the special times and the reason each one is there
            special = {}
            if a == jet.Home_base:
                special[jet.jet_begin] = "jet_begin"
                special[jet.jet_end] = "jet_end"
            for r in requests:
                if r.origin == a and request_possible(jet, r):
                    special[earliest_pickup(jet, r)] = f"pickup request {r.id}"

            print(f"\nAirport {a}: {len(grid)} allowed takeoff times")
            print("  first 10:", [hhmm(t) for t in grid[:10]])
            print("  special times:")
            for t, why in sorted(special.items()):
                print(f"    {t:4d} min ({hhmm(t)})  <- {why}")
