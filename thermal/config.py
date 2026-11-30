"""Physical constants and model parameters.

The room is modelled as a 2D plan view (looking down at the floor). Each grid
cell represents a column of air of height `height`. Temperature evolves by

    dT/dt = alpha * lap(T)            diffusion / turbulent mixing
          - (u, v) . grad(T)          advection by airflow (upwind)
          + q                         heat from servers   [K/s]
          - h * (T - T_supply)        cold air injected at floor vents
"""
from dataclasses import dataclass

RHO_CP = 1.2 * 1005.0  # volumetric heat capacity of air  [J / (m^3 K)]


@dataclass
class PhysicsParams:
    alpha: float = 0.02              # effective (turbulent) diffusivity [m^2/s]
    height: float = 2.0              # air column height represented by a cell [m]
    vent_relax: float = 10.0         # how fast vent cells approach supply temp at 100% fan [1/s]
    server_airflow_per_kw: float = 0.07  # server fan airflow per kW of IT load [m^3/s]
                                         # (~150 CFM/kW, i.e. ~12 K rise across the rack)
    max_speed: float = 2.5           # clip for the airflow field [m/s]
    crac_airflow_max: float = 12.0   # volumetric airflow of one CRAC at 100% fan [m^3/s]
    crac_fan_power_max: float = 7.5  # fan power of one CRAC at 100% fan [kW]
    t_init: float = 22.0             # initial room temperature [C]
    inlet_limit: float = 27.0        # ASHRAE recommended max rack-inlet temperature [C]
    cfl: float = 0.9                 # safety factor on the explicit stability limit
