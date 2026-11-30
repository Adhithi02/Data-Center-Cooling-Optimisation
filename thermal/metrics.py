"""Derived quantities: rack inlet/outlet temperatures, CRAC loads and the
cooling-power model used by the optimiser."""
import numpy as np

from .config import RHO_CP


def rack_inlet_temps(room, T):
    return np.array([float(T[ii, sj].mean()) for ii, sj in room.inlet_slices])


def rack_max_inlet_temps(room, T):
    return np.array([float(T[ii, sj].max()) for ii, sj in room.inlet_slices])


def crac_return_temps(room, T):
    return np.array([float(T[room.return_owner == k].mean()) for k in range(len(room.cracs))])


def cop(t_supply):
    """Chiller coefficient of performance vs supply temperature [C].

    Empirical CRAC model from HP Labs (Moore et al., USENIX 2005): warmer
    supply air -> chiller works less hard -> higher COP.
    """
    t = np.asarray(t_supply, dtype=float)
    return 0.0068 * t**2 + 0.0008 * t + 0.458


def cooling_power(room, T, fans, supply_temps):
    """Electrical power [kW] spent on cooling for a given (steady) state.

    At steady state the CRACs must remove the whole IT load. Each unit's share
    is proportional to the heat it actually picks up (airflow x temperature
    rise). Chiller power = share / COP(T_supply); fan power ~ fan^3 (affinity law).
    """
    p = room.p
    fans = np.asarray(fans, float)
    ts = np.asarray(supply_temps, float)
    t_ret = crac_return_temps(room, T)
    picked = RHO_CP * p.crac_airflow_max * fans * np.maximum(t_ret - ts, 0.0)
    share = picked / picked.sum() if picked.sum() > 0 else np.full(len(fans), 1 / len(fans))
    chiller = room.it_load_kw() * share / cop(ts)
    fan = p.crac_fan_power_max * fans**3
    return {
        "chiller_kw": chiller,
        "fan_kw": fan,
        "total_kw": float(chiller.sum() + fan.sum()),
        "return_temps": t_ret,
        "pue_cooling": float(1 + (chiller.sum() + fan.sum()) / room.it_load_kw()),
    }
