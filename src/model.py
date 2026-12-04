"""
The optimisation model. Constraint generation and cost function.
"""

#from . import *
from scipy import optimize
from datetime import timedelta, datetime

class Timestamp:
    def __init__(self, time):
        self.value = datetime.fromtimestamp(time)

class Duration:
    def __init__(self, minutes):
        self.value = timedelta(minutes=minutes)

class Hub:
    """
    An airport. It is assumed the turn-around time for each aircraft is the same, regardless of type.
    """
    def __init__(self,
                 coordinates: tuple,
                 turn_around: Duration,
                 id: None|int = None):
        self.coordinates = coordinates  # [tuple: (lat, lon)]
        self.turn_around = turn_around  # [timestamp]
        self.id = id

class Jet:
    """
    An aircraft.
    """
    def __init__(self,
                 home_base: Hub,
                 jet_begin: Timestamp,
                 jet_end: Timestamp,
                 seating_capacity: int,
                 max_fly_time: float,
                 max_weight: float,
                 id: None|int = None):
        self.home_base = home_base.id
        self.jet_begin = jet_begin                # [timestamp]
        self.jet_end = jet_end                    # [timestamp]
        self.seating_capacity = seating_capacity  # [# of passengers]
        self.max_fly_time = max_fly_time          # [minutes]
        self.max_weight = max_weight              # [kg]
        self.id = id                              # [-]

class Airbus(Jet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args,
                         seating_capacity = 1,
                         max_fly_time = 600,
                         max_weight = 5000,
                         **kwargs)

class Network:
    def __init__(self):
        # Python lists for now. All internal variables
        self._hubs = []
        self._jets = []
        self._requests = []

    def register_new_hub(self, *args, **kwargs):
        hub = Hub(*args, id=len(self._hubs), **kwargs)
        self._hubs.append(hub)

    def register_new_jet(self, *args, **kwargs):
        jet = Jet(*args, id=len(self._jets), **kwargs)
        self._jets.append(jet)

    def register_new_request(self, *args, **kwargs):
        request = Request(*args, id=len(self._requests), **kwargs)
        self._requests.append(request)

    def get_hub(self, id):
        return self._hubs[id]

    def get_jet(self, id):
        return self._jets[id]

    def get_request(self, id):
        return self._requests[id]

    def get_decision_variables(self):
        # (jet, from, to): binary
        # (jet, from, to): binary

        # Jet j, flight f: departure time
        # Jet j, flight f: destination [binary]
        # Request r:       served by flight f (on jet J, though f should be unique)

        pass

    def get_linear_model(self):
        # First, define decision variables
        decision_variables = self.get_decision_variables()
        # Then, determine inequality constraints
        # Then, determine equality constraints
        # Finally, some self-checks

        pass

    def solve(self):
        # TODO assert that each request can on its own be served (and is not for more passengers than fit in an airplane, for example)

        cost_coefficients, ineq_coefficients, ineq_constraints, eq_coefficients, eq_constraints = self.get_linear_model()
        solution = optimize.linprog(cost_coefficients,
                                    A_ub=ineq_coefficients,
                                    b_ub=ineq_constraints,
                                    A_eq=eq_coefficients,
                                    b_eq=eq_constraints)  #TODO Change this to milp
        return solution


class Request:
    def __init__(self,
                 origin: Hub,
                 destination: Hub,
                 earliest: Timestamp,
                 latest: Timestamp,
                 passengers: int,
                 weight: float,
                 id: None|int = None):
        self.origin      = origin.id
        self.destination = destination.id
        assert self.origin != self.destination, "Cannot request transport from and to the same hub"

        self.earliest    = earliest # [timestamp]
        self.latest      = latest   # [timestamp]
        assert self.latest >= self.earliest, "Incompatible timing constraints"

        self.passengers = passengers
        self.weight = weight

        self.id = id