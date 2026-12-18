"""
The optimisation model. Constraint generation and cost function.
"""
import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from scipy import sparse
from scipy.optimize import LinearConstraint

#from . import *
from scipy import optimize


@dataclass(frozen=True)
class TimeGrid:
    """
    The time discretisation. Hubs, jets and requests keep real times (datetime / timedelta);
    the model only works with integer step indices. All conversion happens here.

    Step k covers [t0 + k*dt, t0 + (k+1)*dt).
    """
    t0: datetime    # moment of step 0
    dt: timedelta   # length of one step

    def steps(self, duration: timedelta, up: bool) -> int:
        """Duration as a whole number of steps. up=True rounds up, up=False rounds down."""
        n = duration / self.dt
        # the small tolerance stops 3.0000000001 becoming 4 (or 2.9999999999 becoming 2)
        return math.ceil(n - 1e-9) if up else math.floor(n + 1e-9)

    def index(self, moment: datetime, up: bool) -> int:
        """Step index of a moment. up=True rounds up, up=False rounds down."""
        assert moment >= self.t0, f"{moment} is before the start of the grid ({self.t0})"
        return self.steps(moment - self.t0, up)

    def to_datetime(self, step: float) -> datetime:
        """Moment at which (possibly fractional) step starts. For plots and labels."""
        return self.t0 + step * self.dt

    def at(self, hh_mm: str) -> datetime:
        """Clock time on the day of t0, e.g. grid.at("07:30")."""
        return datetime.combine(self.t0.date(), datetime.strptime(hh_mm, "%H:%M").time())

    def clock(self, step: float) -> str:
        """Step index as a clock label, e.g. "07:30"."""
        return self.to_datetime(step).strftime("%H:%M")


class Hub:
    """
    An airport. It is assumed the turn-around time for each aircraft is the same, regardless of type.
    """
    def __init__(self,
                 coordinates: tuple,
                 turn_around: timedelta = timedelta(0),
                 id: None|int = None):
        self.coordinates = coordinates  # [tuple: (x, y)] in the network's distance unit
        self.turn_around = turn_around  # [timedelta]
        self.id = id

class Jet:
    """
    An aircraft.
    """
    def __init__(self,
                 home_base: Hub,
                 jet_begin: datetime,
                 jet_end: datetime,
                 seating_capacity: int,
                 max_fly_time: timedelta,
                 max_weight: float,
                 speed: float = 1.,
                 id: None|int = None):
        self.home_base = home_base.id
        self.jet_begin = jet_begin                 # [datetime]
        self.jet_end = jet_end                     # [datetime]
        self.seating_capacity = seating_capacity   # [# of passengers]
        self.max_fly_time = max_fly_time           # [timedelta]
        self.max_weight = max_weight               # [kg]
        self.speed = speed                         # [km/h]
        self.id = id                               # [-]

        # Set by Network.discretise(), in steps of the network's TimeGrid
        self.begin_step = None
        self.end_step = None

class Airbus(Jet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args,
                         seating_capacity = 1,
                         max_fly_time = timedelta(minutes=600),
                         max_weight = 5000,
                         **kwargs)

class Request:
    def __init__(self,
                 origin: Hub,
                 destination: Hub,
                 earliest: datetime,
                 latest: datetime,
                 passengers: int = 0,
                 weight: float = 0,
                 id: None|int = None):
        self.origin      = origin.id
        self.destination = destination.id
        assert self.origin != self.destination, "Cannot request transport from and to the same hub"

        self.earliest    = earliest # [datetime] earliest departure
        self.latest      = latest   # [datetime] latest arrival
        assert self.latest >= self.earliest, "Incompatible timing constraints"

        # Set by Network.discretise(), in steps of the network's TimeGrid
        self.earliest_step = None
        self.latest_step = None

        self.passengers = passengers
        self.weight = weight

        self.id = id

class DecisionVariable():
    def __init__(self,
                 id: None|int = None):
        self.id = id
        self._unique_properties = []

    def get_unique(self):
        return tuple(up for up in self._unique_properties)

class ArcUsed(DecisionVariable):
    def __init__(self,
                 origin: Hub,
                 destination: Hub,
                 jet: Jet,
                 timestamp: int,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.origin = origin
        self.destination = destination
        self.jet = jet
        self.timestamp = int(timestamp)

        self._unique_properties = [self.origin.id, self.destination.id, self.jet.id, self.timestamp]

        self.integrality = 1    # Integer
        self.lower = 0          # Binary constraint
        self.upper = 1          # Binary constraint


class RequestServed(DecisionVariable):
    def __init__(self,
                 origin: Hub,
                 destination: Hub,
                 jet: Jet,
                 timestamp: int,
                 request: Request,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.origin = origin
        self.destination = destination
        self.jet = jet
        self.timestamp = int(timestamp)
        self.request = request

        self._unique_properties = [self.origin.id, self.destination.id, self.jet.id, self.timestamp, self.request]

        self.integrality = 1  # Integer
        self.lower = 0  # Binary constraint
        self.upper = 1  # Binary constraint

class Constraint:
    def __init__(self, lower: float|int, upper: float|int):
        self.id = None
        self._coefficients = []
        self._coefficient_idxs = []
        self.lower = lower
        self.upper = upper

    def register_coefficient(self, index: DecisionVariable, value: float):
        self._coefficient_idxs.append(index.id)
        self._coefficients.append(value)

class Network:
    def __init__(self, grid: TimeGrid, speed: float = 1.0) -> None:
        # Python lists for now. All internal variables
        self._hubs = []
        self._jets = []
        self._requests = []

        self._decision_variables = []
        self._variable_tree = {}
        self._constraints = []

        self.grid = grid            # time discretisation, see TimeGrid
        self.speed = speed          # [distance units per hour]
        self._travel_times = {}     # (origin_id, destination_id) -> steps
        self._timesteps = []

    @staticmethod
    def distance(h_from: Hub, h_to: Hub) -> float:
        (x0, y0), (x1, y1) = h_from.coordinates, h_to.coordinates
        return math.hypot(x1 - x0, y1 - y0)

    def flight_duration(self, h_from: Hub, h_to: Hub) -> timedelta:
        """Real (not discretised) flying time between two hubs."""
        return timedelta(hours=self.distance(h_from, h_to) / self.speed)

    def discretise(self):
        """
        Convert every real time and duration to steps of self.grid. Each quantity rounds in the
        direction that keeps the discrete model at least as strict as reality:
            earliest departure, jet_begin       -> up
            latest arrival, jet_end             -> down
            travel time                         -> up
        """
        g = self.grid

        self._travel_times = {}
        for o in self._hubs:
            for d in self._hubs:
                if o.id == d.id:
                    steps = 1   # a waiting arc spans exactly one step
                else:
                    steps = max(1, g.steps(self.flight_duration(o, d), up=True))
                self._travel_times[o.id, d.id] = steps

        for j in self._jets:
            j.begin_step = g.index(j.jet_begin, up=True)
            j.end_step = g.index(j.jet_end, up=False)
            assert j.end_step >= j.begin_step, f"jet {j.id}: working period is shorter than one step"

        for r in self._requests:
            r.earliest_step = g.index(r.earliest, up=True)
            r.latest_step = g.index(r.latest, up=False)
            assert r.latest_step >= r.earliest_step, f"request {r.id}: window is shorter than one step"

        # The horizon must cover every request window and every jet's working period
        first = min([r.earliest_step for r in self._requests] + [j.begin_step for j in self._jets])
        last = max([r.latest_step for r in self._requests] + [j.end_step for j in self._jets])
        self._timesteps = list(range(first, last + 1))

    def travel_time(self, origin: int, destination: int) -> int:
        """Travel time in steps (already discretised and rounded up)."""
        return self._travel_times[origin, destination]

    def register_new_hub(self, *args, **kwargs) -> Hub:
        hub = Hub(*args, id=len(self._hubs), **kwargs)
        self._hubs.append(hub)
        return hub

    def register_new_jet(self, *args, **kwargs) -> Jet:
        jet = Jet(*args, id=len(self._jets), **kwargs)
        self._jets.append(jet)
        return jet

    def register_new_request(self, *args, **kwargs) -> Request:
        request = Request(*args, id=len(self._requests), **kwargs)
        self._requests.append(request)
        return request

    def get_hub(self, id):
        return self._hubs[id]

    def get_jet(self, id):
        return self._jets[id]

    def get_request(self, id):
        return self._requests[id]

    def _register_decision_variable(self, decision_variable: DecisionVariable):
        decision_variable.id = len(self._decision_variables)
        self._decision_variables.append(decision_variable)
        self._variable_tree[decision_variable.get_unique()] = decision_variable.id
        #print(
        #   f"Registering decision variable: {decision_variable.get_unique()}")

    def _clear_decision_variables(self):
        self._decision_variables = []
        self._variable_tree = {}

    def get_decision_variable(self, origin, destination, jet, timestamp, request=None):
        key = (origin, destination, jet, timestamp)
        if request is not None:
            key += (request,)

        if key in self._variable_tree.keys():
            return self._decision_variables[self._variable_tree[key]]
        else: return None

    def register_decision_variables(self):
        # Needs discretise() to have run: uses self._timesteps and the *_step attributes
        self._clear_decision_variables()
        arcs = [(i, j) for i in self._hubs for j in self._hubs]

        for a in arcs:
            if a[0].id == a[1].id: pass # allow matching arrival and departures (for waiting arcs)
            for j in self._jets:
                for t in self._timesteps:
                    # print(f"Registering decision variable: from {chr(ord('@')+a[0].id+1)} to {chr(ord('@')+a[1].id+1)} in jet {j.id} leaving at t={t}")
                    variable = ArcUsed(a[0], a[1], j, t)
                    self._register_decision_variable(variable)

        for a in arcs:
            if a[0].id == a[1].id: pass # allow matching arrival and departures (for waiting arcs)
            for r in self._requests:
                for t in range(r.earliest_step, r.latest_step - self.travel_time(a[0].id, a[1].id) + 1):
                    for j in self._jets:
                        variable = RequestServed(a[0], a[1], j, t, r.id)
                        self._register_decision_variable(variable)

    def register_constraint(self, constraint: Constraint):
        self._constraints.append(constraint)

    def get_constraints(self):
        # All constraints as one sparse matrix: only non-zero coefficients are stored, so memory
        # grows with the number of coefficients instead of (#constraints x #variables).
        # Duplicate (row, column) entries are summed, like np.add.at did before.
        rows, cols, values, lower, upper = [], [], [], [], []
        for row, constraint in enumerate(self._constraints):
            rows += [row] * len(constraint._coefficient_idxs)
            cols += constraint._coefficient_idxs
            values += constraint._coefficients
            lower.append(constraint.lower)
            upper.append(constraint.upper)

        A = sparse.csr_array((values, (rows, cols)),
                             shape=(len(self._constraints), len(self._decision_variables)))
        return [LinearConstraint(A, lower, upper)]

    def get_decision_variables(self):
        lower, upper, integrality = [], [], []
        for dv in self._decision_variables:
            lower.append(dv.lower)
            upper.append(dv.upper)
            integrality.append(dv.integrality)
        return optimize.Bounds(lower, upper, True), integrality

    def get_linear_model(self):
        self._constraints = []  # rebuilt on every call, otherwise a second call duplicates all rows
        # First, convert all times to steps, then define decision variables
        self.discretise()
        self.register_decision_variables()

        # Flow conservation
        # Sum of aircraft arrivals (per jet and hub) equals the sum of departures (per jet and hub)
        # (R1): The jet begins and ends the itinerary at home_base(j)
        # (R2): The jet begins the itinerary no earlier than jet_begin(j) and ends the itinerary no later than jet_end(j)
        for j in self._jets: # Jet being considered
            for n in self._hubs: # Node being considered
                for t in self._timesteps:
                    balance = 0
                    if n.id == j.home_base and t == j.begin_step: balance = -1
                    if n.id == j.home_base and t == j.end_step: balance = 1

                    constraint = Constraint(balance, balance)
                    for h in self._hubs:
                        if n.id == h.id: pass   # allow matching arrival and departures (for waiting arcs)

                        dv = self.get_decision_variable(origin=h.id,
                                                        destination=n.id,
                                                        jet=j.id,
                                                        timestamp=t - self.travel_time(h.id, n.id))
                        if dv is not None:
                            constraint.register_coefficient(dv, 1)

                        dv = self.get_decision_variable(origin=n.id,
                                                        destination=h.id,
                                                        jet=j.id,
                                                        timestamp=t)
                        if dv is not None:
                            constraint.register_coefficient(dv, -1)
                    self.register_constraint(constraint)

        # (R3): The jet never carries more than capacity(j) passengers on a flight
        # (R4): The jet never carries more than max_weight(j) weight on a ﬂight
        for j in self._jets:
            for h_from in self._hubs:
                for h_to in self._hubs:
                    if h_from.id == h_to.id: continue  # No constraints for jets waiting for their next flight
                    for t in self._timesteps:
                        capacity_constraint = Constraint(-np.inf, j.seating_capacity)
                        weight_constraint = Constraint(-np.inf, j.max_weight)
                        for r in self._requests:
                            dv = self.get_decision_variable(origin=h_from.id,
                                                            destination=h_to.id,
                                                            jet=j.id,
                                                            timestamp=t,
                                                            request=r.id)
                            if dv is not None:
                                capacity_constraint.register_coefficient(dv, r.passengers)
                                weight_constraint.register_coefficient(dv, r.weight)
                        self.register_constraint(capacity_constraint)
                        self.register_constraint(weight_constraint)

        # (R5): The jet does not fly more than max_ﬂy_time(j) minutes during a day
        # Uses real flying minutes, not the rounded-up step counts: this budget is a plain sum and
        # does not need the time grid.
        for j in self._jets:
            flight_time_constraint = Constraint(-np.inf, j.max_fly_time / timedelta(minutes=1))
            for h_from in self._hubs:
                for h_to in self._hubs:
                    if h_from.id == h_to.id: continue  # No constraints for jets waiting for their next flight
                    for t in self._timesteps:
                        dv = self.get_decision_variable(origin=h_from.id,
                                                        destination=h_to.id,
                                                        jet=j.id,
                                                        timestamp=t)
                        flight_time_constraint.register_coefficient(dv, self.flight_duration(h_from, h_to) / timedelta(minutes=1))
            self.register_constraint(flight_time_constraint)

        # (R6): The service requirements of passengers transported by the jet are met; that is, passengers are
        # picked up at their origin and dropped off at their destination within their specified time window with
        # at most one intermediate stop, and without changing airplanes during their trip (if so required!).
        for r in self._requests:
            # Origin
            request_served_origin = Constraint(1, 1)
            for h_to in self._hubs:
                if r.origin == h_to.id: continue  # Make sure that staying at an airport cannot serve a request
                for t in self._timesteps:
                    for jet in self._jets:
                        dv = self.get_decision_variable(origin=r.origin,
                                                        destination=h_to.id,
                                                        jet=jet.id,
                                                        timestamp=t,
                                                        request=r.id)
                        if dv is not None:
                            request_served_origin.register_coefficient(dv, 1)
            self.register_constraint(request_served_origin)

            # Destination
            request_served_destination = Constraint(1, 1)
            for h_from in self._hubs:
                if h_from.id == r.destination: continue  # Make sure that staying at an airport cannot serve a request
                for t in self._timesteps:
                    for jet in self._jets:
                        dv = self.get_decision_variable(origin=h_from.id,
                                                        destination=r.destination,
                                                        jet=jet.id,
                                                        timestamp=t,
                                                        request=r.id)
                        if dv is not None:
                            request_served_destination.register_coefficient(dv, 1)
            self.register_constraint(request_served_destination)

            # No legs back into the origin
            request_into_origin = Constraint(0, 0)
            for h_from in self._hubs:
                if h_from.id == r.origin: continue  # waiting at the origin is fine
                for t in self._timesteps:
                    for jet in self._jets:
                        dv = self.get_decision_variable(origin=h_from.id,
                                                        destination=r.origin,
                                                        jet=jet.id,
                                                        timestamp=t,
                                                        request=r.id)
                        if dv is not None:
                            request_into_origin.register_coefficient(dv, 1)
            self.register_constraint(request_into_origin)

            # No legs out of the destination
            request_out_of_destination = Constraint(0, 0)
            for h_to in self._hubs:
                if h_to.id == r.destination: continue  # waiting at the destination is fine
                for t in self._timesteps:
                    for jet in self._jets:
                        dv = self.get_decision_variable(origin=r.destination,
                                                        destination=h_to.id,
                                                        jet=jet.id,
                                                        timestamp=t,
                                                        request=r.id)
                        if dv is not None:
                            request_out_of_destination.register_coefficient(dv, 1)
            self.register_constraint(request_out_of_destination)

            # Intermediate (continuity)
            for hub in self._hubs:
                if hub.id == r.origin or hub.id == r.destination: continue
                for t in self._timesteps:
                    request_served_continuity = Constraint(0, 0)
                    for jet in self._jets:
                        for origin_destination_hub in self._hubs:
                            incoming = self.get_decision_variable(origin=origin_destination_hub.id,
                                                                  destination=hub.id,
                                                                  jet=jet.id,
                                                                  timestamp=t - self.travel_time(origin_destination_hub.id, hub.id),
                                                                  request=r.id)
                            outgoing = self.get_decision_variable(origin=hub.id,
                                                                  destination=origin_destination_hub.id,
                                                                  jet=jet.id,
                                                                  timestamp=t,
                                                                  request=r.id)

                            if incoming is not None:
                                request_served_continuity.register_coefficient(incoming, 1)
                            if outgoing is not None:
                                request_served_continuity.register_coefficient(outgoing, -1)
                    self.register_constraint(request_served_continuity)

        # TODO:
        # - Turn around time constraint
        # - Transfer constraints

        # Linking constraint (a request can only be on a flight if a jet actually flies that flight)
        for r in self._decision_variables:
            if isinstance(r, RequestServed):
                # skip self-arcs for linking (so that waiting at an airport does not require another aircraft to wait there as well)
                if (r.origin.id == r.destination.id): continue

                flight_dv = self.get_decision_variable(origin=r.origin.id,
                                                       destination=r.destination.id,
                                                       jet=r.jet.id,
                                                       timestamp=r.timestamp)
                constraint = Constraint(-np.inf, 0)
                constraint.register_coefficient(flight_dv, -1)  # -y: jet j flies o->d, departing at t
                constraint.register_coefficient(r, 1)     # +x: request r is on that flight
                self.register_constraint(constraint)

        cost_coefficients = np.zeros(len(self._decision_variables))
        for h_from in self._hubs:
            for h_to in self._hubs:

                for j in self._jets:
                    for t in self._timesteps:
                        dv = self.get_decision_variable(origin=h_from.id,
                                                        destination=h_to.id,
                                                        jet=j.id,
                                                        timestamp=t)
                        cost_coefficients[dv.id] = np.sqrt((h_to.coordinates[0] - h_from.coordinates[0])**2 +
                                                           (h_to.coordinates[1] - h_from.coordinates[1])**2)
                        # TODO Make this a more intelligent lookup. For now, this minimises total distance, not necessarily cost.

        constraints = self.get_constraints()
        bounds, integrality = self.get_decision_variables()
        return cost_coefficients, integrality, bounds, constraints

    def parse_solution(self, solution):
        active_decision_variables = []
        assert solution.success, "Solver did not return a solution"

        arcs = []
        requests_served = []

        for index, value in enumerate(solution.x):
            if value > 0:
                dv = self._decision_variables[index]
                if isinstance(dv, RequestServed):
                    requests_served.append(dv)
                if isinstance(dv, ArcUsed):
                    arcs.append(dv)

        jet_itineraries = {}
        for j in self._jets:
            jet_itinerary = []
            for a in arcs:
                if a.jet == j:
                    jet_itinerary.append(a)
            jet_itinerary.sort(key=lambda x: x.timestamp)
            jet_itineraries[j.id] = jet_itinerary

        hub_itineraries = {}
        for h in self._hubs:
            hub_itinerary = []
            for a in arcs:
                if (a.origin == h or a.destination == h) and a.origin.id != a.destination.id:
                    hub_itinerary.append(a)
            hub_itinerary.sort(key=lambda x: x.timestamp)
            hub_itineraries[h.id] = hub_itinerary

        request_itineraries = {}
        for r in self._requests:
            request_itinerary = []
            for rs in requests_served:
                if rs.request == r.id:
                    request_itinerary.append(rs)
            request_itinerary.sort(key=lambda x: x.timestamp)
            request_itineraries[r.id] = request_itinerary

        return {"raw_arcs": arcs, "raw_requests": requests_served, "jet_itineraries": jet_itineraries, "hub_itineraries": hub_itineraries, "request_itineraries": request_itineraries}

    def solve(self):
        # TODO assert that each request can on its own be served (and is not for more passengers than fit in an airplane, for example)

        cost_coefficients, decision_variable_types, bounds, constraints = self.get_linear_model()

        solution = optimize.milp(cost_coefficients,
                                 integrality=decision_variable_types,
                                 bounds=bounds,
                                 constraints=constraints,
                                 options={'disp': False})

        if not solution.success:
            raise SystemExit(f"MILP not solved: {solution.message}")
        return solution

if __name__ == '__main__':
    # Small test case; only runs with `python -m src.model`, not on import.
    # One-hour steps from midnight; distances in abstract units, 1 unit per hour.
    grid = TimeGrid(t0=datetime(2026, 1, 1, 0, 0), dt=timedelta(hours=1))
    at = grid.at

    net = Network(grid=grid, speed=1)
    hub_a = net.register_new_hub(coordinates=(0, 0), turn_around=timedelta(hours=1))
    hub_b = net.register_new_hub(coordinates=(3, 0), turn_around=timedelta(hours=1))
    hub_c = net.register_new_hub(coordinates=(4.1666666666667, 2.7638539919628), turn_around=timedelta(hours=1))
    jet_a   = net.register_new_jet(home_base=hub_a,
                                   jet_begin=at("00:00"),
                                   jet_end=at("14:00"),
                                   seating_capacity=200,
                                   max_fly_time=timedelta(hours=10),
                                   max_weight=100,
                                   speed=1)

    jet_b   = net.register_new_jet(home_base=hub_b,
                                   jet_begin=at("00:00"),
                                   jet_end=at("14:00"),
                                   seating_capacity=200,
                                   max_fly_time=timedelta(hours=10),
                                   max_weight=100,
                                   speed=1)

    r1    = net.register_new_request(origin=hub_a,
                                     destination=hub_b,
                                     earliest=at("01:00"),
                                     latest=at("05:00"))
    r2    = net.register_new_request(origin=hub_a,
                                     destination=hub_c,
                                     earliest=at("01:00"),
                                     latest=at("08:00"))
    r3    = net.register_new_request(origin=hub_b,
                                     destination=hub_c,
                                     earliest=at("04:00"),
                                     latest=at("09:00"))

    solution = net.solve()
    processed = net.parse_solution(solution)
    print("Finished.")