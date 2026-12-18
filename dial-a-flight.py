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
    print(solution)

    data.plot_airports()
    data.print_data()

    cost_coefficients, decision_variable_types, bounds, constraints = net.get_linear_model()

    # TODO: Loop over the sensitivity function with new constraint and bound to change
    sensitivity.sensitivity(cost_coefficients, 
                            constraints, 
                            decision_variable_types, 
                            bounds, solution)
    

    
