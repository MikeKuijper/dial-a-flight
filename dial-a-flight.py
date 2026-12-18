from datetime import datetime, timedelta

from src import data
from src.model import Network, TimeGrid
from src import sensitivity

if __name__ == '__main__':

    
    grid = TimeGrid(t0=datetime(2026, 1, 1), dt=timedelta(minutes=data.dt))
    t = lambda minutes: grid.t0 + timedelta(minutes=minutes)

    net = Network(grid=grid, speed=data.Flying_speed)  # km/h

    hubs = {name: net.register_new_hub(coordinates=(ap.x, ap.y),
                                       turn_around=timedelta(minutes=ap.turnaround))
            for name, ap in data.airports.items()}

    for j in data.jets:
        net.register_new_jet(home_base=hubs[j.Home_base],
                             jet_begin=t(j.jet_begin),
                             jet_end=t(j.jet_end),
                             seating_capacity=j.capacity,
                             max_fly_time=timedelta(minutes=j.max_fly_time),
                             max_weight=j.max_weight,
                             speed=data.Flying_speed)

    for r in data.requests:
        net.register_new_request(origin=hubs[r.origin],
                                 destination=hubs[r.destination],
                                 earliest=t(r.earliest),
                                 latest=t(r.latest),
                                 passengers=r.passengers,
                                 weight=r.weight)

    
    solution = net.solve()
    print(f"cost MILP: {solution.fun}")

    data.plot_airports()
    #data.print_data()

    # Sensitivity analysis: change one parameter at a time, re-solve, compare with the base case.
    # Each entry: (object, attribute, list of new values)
    changes = []
    for jet in net._jets:
        changes += [
            (jet, "seating_capacity", [jet.seating_capacity - 1, jet.seating_capacity + 1]),
            (jet, "max_weight",       [jet.max_weight - 100, jet.max_weight + 100]),
            (jet, "max_fly_time",     [jet.max_fly_time - timedelta(minutes=30),
                                       jet.max_fly_time + timedelta(minutes=30)]),
        ]

    base_cost = solution.fun
    results = []
    for obj, attr, values in changes:
        original = getattr(obj, attr)
        for value in values:
            setattr(obj, attr, value)
            label = f"{type(obj).__name__} {obj.id} {attr} = {value}"
            try:
                res = net.solve()
            except SystemExit as e:  # solve() exits on an infeasible model; here that is a valid outcome
                print(f"{label}: {e}")
                results.append((label, None, None))
                continue
            c, integ, bnds, cons = net.get_linear_model()
            sens = sensitivity.sensitivity(c, cons, integ, bnds, res)
            print(f"{label}: cost {res.fun:.2f} (change {res.fun - base_cost:+.2f}), LP gap {sens['gap']:.2f}")
            results.append((label, res, sens))
        setattr(obj, attr, original)  # put the original value back before the next change
