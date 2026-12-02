"""
The optimisation model. Constraint generation and cost function.
"""

from . import *

class Time:
    def __init__(self, time):
        self.value = time

class DeltaTime:
    def __init__(self, minutes):
        self.value = minutes

class Hub:
    """
    An airport. It is assumed the turn-around time for each aircraft is the same, regardless of type.
    """
    def __init__(self,
                 coordinates: tuple,
                 turn_around: DeltaTime,
                 id: None|int = None):
        self.coordinates = coordinates
        self.turn_around = turn_around
        self.id = id

class Jet:
    """
    An aircraft. It is assumed the turn-around time for each aircraft is the same, regardless of type.
    """
    def __init__(self,
                 home_base: Hub,
                 jet_begin: Time,
                 jet_end: Time,
                 seating_capacity: int,
                 max_fly_time: float,
                 max_weight: float,
                 id: None|int = None):
        self.home_base = home_base.id
        self.jet_begin = jet_begin
        self.jet_end = jet_end
        self.seating_capacity = seating_capacity
        self.max_fly_time = max_fly_time
        self.max_weight = max_weight
        self.id = id

class Airbus(Jet):
    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

class Network:
    def __init__(self):
        self.hubs = []
        self.jets = []

    def register_new_hub(self, *args, **kwargs):
        hub = Hub(*args, id=len(self.hubs), **kwargs)
        self.hubs.append(hub)

    def register_new_jet(self, *args, **kwargs):
        jet = Jet(*args, id=len(self.jets), **kwargs)
        self.jets.append(jet)


class Request:
    def __init__(self,
                 origin: Hub,
                 destination: Hub,
                 earliest: Time,
                 latest: Time,
                 passengers: int,
                 weight: float):
        self.origin      = origin.id
        self.destination = destination.id
        assert self.origin != self.destination, "Cannot request transport from and to the same hub"

        self.earliest    = earliest
        self.latest      = latest
        assert self.latest >= self.earliest, "Incompatible timing constraints"

        self.passengers = passengers
        self.weight = weight