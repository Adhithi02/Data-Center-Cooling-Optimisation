"""Intelligent data-center cooling optimisation with parallel thermal simulation."""
import warnings

# small grids / few active tiles -> low GPU occupancy; expected, not worth a warning
warnings.filterwarnings("ignore", message=r"Grid size \d+ will likely result in GPU under-utilization")
warnings.filterwarnings("ignore", message=r".*Host array used in CUDA kernel")

from .config import PhysicsParams, RHO_CP
from .room import Room, Rack, CRAC, hot_cold_aisle_room
from .simulation import Simulation

__all__ = ["PhysicsParams", "RHO_CP", "Room", "Rack", "CRAC",
           "hot_cold_aisle_room", "Simulation"]
