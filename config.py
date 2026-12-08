"""Configuration loader: YAML files → dataclasses.

Public functions:
    load_simulation_config(path)                    →  SimulationConfig
    load_vehicle(path, propellant)                  →  Vehicle

Paths inside SimulationConfig are resolved relative to the simulation.yaml
file itself; paths inside Vehicle are resolved relative to vehicle.yaml.

The ``Vehicle`` dataclass holds both user-specified wet properties and
derived dry properties.  Dry properties are computed once during loading
by subtracting the propellant contribution (from the ``PropellantModel``)
from the wet values.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

from motor import PropellantModel, MotorData, load_motor, build_propellant_model


# ---------------------------------------------------------------------------
# Shared geographic sub-types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MonitorStation:
    name: str
    latitude: float   # degrees
    longitude: float  # degrees
    radius: float     # metres


@dataclass(frozen=True)
class MapMarker:
    name: str
    latitude: float   # degrees
    longitude: float  # degrees


# ---------------------------------------------------------------------------
# Simulation config dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SiteConfig:
    latitude: float                                # degrees
    longitude: float                               # degrees
    elevation: float                               # metres MSL — launch site elevation
    temperature: float | None                      # K — launch site temperature; None → ISA at elevation
    ballistic_exclusion_radius: float              # metres — minimum ballistic landing distance
                                                   # from launch site; used during inclination
                                                   # optimisation (§13.2)
    launch_monitor_radius: float               # metres — radius of the automatic monitor
                                                   # station at the launch site
    altitude_ceiling: float                        # metres
    danger_area: Path
    coastline: Path | None                         # None → sea-landing check disabled
    coastline_mode: str                            # "sea" or "land" (§14.2)
    monitor_stations: tuple[MonitorStation, ...]
    map_markers: tuple[MapMarker, ...]


@dataclass(frozen=True)
class RailConfig:
    azimuth: float | Literal["auto"]              # degrees clockwise from North, or "auto"
    azimuth_range: tuple[float, float] | None     # [min, max] integer search range;
                                                   # required when azimuth == "auto"
    inclination: float | Literal["auto"]          # degrees from horizontal, or "auto"
    inclination_range: tuple[float, float] | None  # [min, max] integer search range;
                                                   # required when inclination == "auto"
    length: float                                  # metres


@dataclass(frozen=True)
class SurfaceWindConfig:
    speed_ms: float        # m/s
    bearing_deg: float     # degrees clockwise from North — direction wind is blowing TOWARDS
    blend_height_m: float  # metres AGL — always required when section is present


@dataclass(frozen=True)
class LaunchConfig:
    rail: RailConfig
    wind_profiles: Path
    surface_wind: SurfaceWindConfig | None  # None → surface override disabled


@dataclass(frozen=True)
class UncertaintiesConfig:
    azimuth_sigma: float          # degrees
    inclination_sigma: float      # degrees
    fin_cant_sigma: float         # degrees
    impulse_factor_sigma: float   # fractional (e.g. 0.067 for 6.7 %)


@dataclass(frozen=True)
class AcceptanceConfig:
    compliance_threshold: float        # fractional (0.0–1.0) of landings inside danger area
    buffer_distance: float             # metres inward from danger area boundary
    sm_subsonic_min: float             # calibres (M < 0.91)
    sm_supersonic_min: float           # calibres (M >= 0.91)
    coastline_check_scenarios: tuple[str, ...]  # scenarios checked for sea landing
    footprint_check_scenarios: tuple[str, ...]  # scenarios whose full trajectory must stay inside danger area
    monitor_check_scenarios: tuple[str, ...]  # scenarios checked for monitor station coverage


@dataclass(frozen=True)
class MonteCarloConfig:
    samples: int
    seed: int
    uncertainties: UncertaintiesConfig
    acceptance: AcceptanceConfig


@dataclass(frozen=True)
class VerificationConfig:
    reference_trajectory: Path  # resolved path to reference CSV
    altitude_tolerance: float   # fractional tolerance on altitude
    mach_tolerance: float       # fractional tolerance on Mach number
    sm_tolerance: float         # fractional tolerance on static margin
    mass_tolerance: float       # fractional tolerance on vehicle mass
    thrust_tolerance: float     # fractional tolerance on thrust
    drag_tolerance: float       # fractional tolerance on drag force (also used for CD)
    cg_tolerance: float         # fractional tolerance on centre of gravity
    cp_tolerance: float         # fractional tolerance on centre of pressure
    exceedance_fraction: float  # fraction of points allowed outside tolerance (0 = strict)
    inclination: float | None   # degrees — override launch.rail.inclination for verification


@dataclass(frozen=True)
class SimulationConfig:
    vehicle: Path           # resolved path to vehicle.yaml
    site: SiteConfig
    launch: LaunchConfig
    monte_carlo: MonteCarloConfig
    verification: VerificationConfig | None  # None → trajectory comparison skipped
    rtol: float = 1.0e-4    # integrator relative tolerance
    atol: float = 1.0e-8    # integrator absolute tolerance


# ---------------------------------------------------------------------------
# Vehicle config dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VehicleGeometry:
    diameter: float              # m — body diameter (from body_diameter_mm)
    nozzle_diameter: float       # m — nozzle exit diameter (from nozzle_diameter_mm)
    fin_span: float              # m — fin semi-span (from components.fins.span_mm)
    _nosecone_length: float      # m — from components.nosecone.length_mm
    _body_tube_length: float     # m — from components.body_tube.length_mm
    _boattail_length: float      # m — from components.boattail.length_mm

    @property
    def length(self) -> float:
        """Total vehicle length [m] — sum of component lengths."""
        return self._nosecone_length + self._body_tube_length + self._boattail_length

    @property
    def fin_cp_radius(self) -> float:
        """Distance from longitudinal axis to fin mid-span [m]."""
        return self.diameter / 2 + self.fin_span / 2

    @property
    def reference_area(self) -> float:
        """π·d²/4 [m²] — derived from diameter."""
        return math.pi * self.diameter ** 2 / 4.0

    @property
    def nozzle_area(self) -> float:
        """π·dₑ²/4 [m²] — nozzle exit area for pressure thrust correction."""
        return math.pi * self.nozzle_diameter ** 2 / 4.0

    @property
    def nozzle_position(self) -> float:
        """Nozzle exit plane [m] — assumed flush with the aft end."""
        return self.length


@dataclass(frozen=True)
class ParachuteConfig:
    """Configuration for a single parachute stage."""
    cd: float                                  # drag coefficient
    diameter: float                            # m — reference diameter
    threshold: float | Literal["apogee"]       # deploy altitude [m AGL] or "apogee"

    @property
    def area(self) -> float:
        """π·d²/4 [m²] — reference area derived from diameter."""
        return math.pi * self.diameter ** 2 / 4.0


@dataclass(frozen=True)
class VehicleRecovery:
    """Recovery system configuration.

    Valid configurations (drogue without main is not permitted):

        both drogue and main  — all up to four scenarios may be active
        main only             — ``drogue_only`` never generated
        neither               — only ``nominal`` generated

    Active descent scenarios derived from this configuration (§9):

        ``nominal``        — always
        ``ballistic``      — at least one parachute configured
        ``drogue_only``    — both drogue AND main configured
        ``premature_main`` — main configured AND ``main.threshold`` is numeric
    """
    drogue: ParachuteConfig | None  # None → no drogue stage
    main: ParachuteConfig | None    # None → no main stage

    @property
    def active_scenarios(self) -> tuple[str, ...]:
        """Return the tuple of active descent scenario names for this recovery config."""
        scenarios: list[str] = ["nominal"]
        if self.drogue is not None or self.main is not None:
            scenarios.append("ballistic")
        if self.drogue is not None and self.main is not None:
            scenarios.append("drogue_only")
        if self.main is not None and isinstance(self.main.threshold, float):
            scenarios.append("premature_main")
        return tuple(scenarios)


@dataclass(frozen=True)
class Vehicle:
    """Complete vehicle description: geometry, mass (wet + dry), recovery, paths.

    Dry mass properties are derived from the wet values and the propellant
    model during construction (see :func:`load_vehicle`).
    """
    geometry: VehicleGeometry
    recovery: VehicleRecovery
    motor: Path               # resolved path to .eng file
    aero_tables: Path         # resolved path to aero tables directory
    fins_aero_table: Path | None  # resolved path to fins component CSV, or None to
                                  # use the filename heuristic in aerodynamics.py

    # Wet mass properties (user-specified)
    wet_mass: float              # kg — total mass at launch
    wet_cg: float                # m from nosecone tip — wet vehicle CG
    wet_inertia_lateral: float   # kg·m² — wet vehicle lateral inertia about wet CG
    wet_inertia_roll: float      # kg·m² — wet vehicle roll inertia about roll axis

    # Derived dry properties (computed once from wet − propellant)
    m_dry: float                 # kg
    cg_dry: float                # m from nosecone tip
    I_roll_dry: float            # kg·m² — roll inertia about roll axis
    I_lateral_dry: float         # kg·m² — lateral inertia about dry CG

    @property
    def reference_area(self) -> float:
        """Convenience accessor — delegates to geometry.reference_area."""
        return self.geometry.reference_area


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _parse_auto(value: object) -> float | Literal["auto"]:
    if value == "auto":
        return "auto"
    return float(value)


def _parse_threshold(value: object) -> float | Literal["apogee"]:
    if value == "apogee":
        return "apogee"
    return float(value)


def _parse_range(value: object) -> tuple[float, float] | None:
    if value is None:
        return None
    return (float(value[0]), float(value[1]))


def load_simulation_config(path: Path | str) -> SimulationConfig:
    """Parse *path* (simulation.yaml) and return a SimulationConfig.

    All file paths are resolved relative to the directory containing the
    simulation.yaml file.
    """
    path = Path(path).resolve()
    base_dir = path.parent

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    def _resolve(p: str) -> Path:
        return (base_dir / p).resolve()

    # -- vehicle path
    vehicle = _resolve(str(raw["vehicle"]))

    # -- site
    site_raw = raw["site"]
    stations_raw = site_raw.get("monitor_stations") or []
    markers_raw = site_raw.get("map_markers") or []
    coastline_raw = site_raw.get("coastline")
    coastline: Path | None = None if coastline_raw is None else _resolve(coastline_raw)
    coastline_mode_raw = str(site_raw.get("coastline_mode", "sea"))
    if coastline_mode_raw not in ("sea", "land"):
        raise ValueError(
            f"coastline_mode must be 'sea' or 'land', got: {coastline_mode_raw!r}"
        )

    # -- site elevation & temperature (optional)
    site_elevation = float(site_raw.get("elevation", 0.0))
    temp_raw = site_raw.get("temperature")
    site_temperature_k: float | None = None
    if temp_raw is not None:
        site_temperature_k = float(temp_raw) + 273.15  # °C → K

    site = SiteConfig(
        latitude=float(site_raw["latitude"]),
        longitude=float(site_raw["longitude"]),
        elevation=site_elevation,
        temperature=site_temperature_k,
        ballistic_exclusion_radius=float(site_raw["ballistic_exclusion_radius"]),
        launch_monitor_radius=float(site_raw["launch_monitor_radius"]),
        altitude_ceiling=float(site_raw["altitude_ceiling"]),
        danger_area=_resolve(site_raw["danger_area"]),
        coastline=coastline,
        coastline_mode=coastline_mode_raw,
        monitor_stations=tuple(
            MonitorStation(
                name=str(s["name"]),
                latitude=float(s["latitude"]),
                longitude=float(s["longitude"]),
                radius=float(s["radius"]),
            )
            for s in stations_raw
        ),
        map_markers=tuple(
            MapMarker(
                name=str(m["name"]),
                latitude=float(m["latitude"]),
                longitude=float(m["longitude"]),
            )
            for m in markers_raw
        ),
    )

    # -- launch
    launch_raw = raw["launch"]
    rail_raw = launch_raw["rail"]
    sw_raw = launch_raw.get("surface_wind")

    surface_wind: SurfaceWindConfig | None
    if sw_raw is not None:
        surface_wind = SurfaceWindConfig(
            speed_ms=float(sw_raw["speed_ms"]),
            bearing_deg=float(sw_raw["bearing_deg"]),
            blend_height_m=float(sw_raw["blend_height_m"]),
        )
    else:
        surface_wind = None

    rail_azimuth = _parse_auto(rail_raw["azimuth"])
    rail_inclination = _parse_auto(rail_raw["inclination"])
    azimuth_range = _parse_range(rail_raw.get("azimuth_range"))
    inclination_range = _parse_range(rail_raw.get("inclination_range"))

    if rail_azimuth == "auto" and azimuth_range is None:
        raise ValueError(
            "launch.rail.azimuth_range is required when azimuth is 'auto'"
        )
    if rail_inclination == "auto" and inclination_range is None:
        raise ValueError(
            "launch.rail.inclination_range is required when inclination is 'auto'"
        )

    _wp = _resolve(launch_raw["wind_profiles"])
    if not _wp.exists():
        raise ValueError(f"wind_profiles path does not exist: {_wp}")
    if _wp.is_file() and _wp.suffix.lower() != ".npz":
        raise ValueError(
            f"wind_profiles must be a .npz file or a directory of .npz files, "
            f"got: {_wp}"
        )

    launch = LaunchConfig(
        rail=RailConfig(
            azimuth=rail_azimuth,
            azimuth_range=azimuth_range,
            inclination=rail_inclination,
            inclination_range=inclination_range,
            length=float(rail_raw["length"]),
        ),
        wind_profiles=_wp,
        surface_wind=surface_wind,
    )

    # -- monte_carlo
    mc_raw = raw["monte_carlo"]
    unc_raw = mc_raw["uncertainties"]
    acc_raw = mc_raw["acceptance"]

    monte_carlo = MonteCarloConfig(
        samples=int(mc_raw["samples"]),
        seed=int(mc_raw["seed"]),
        uncertainties=UncertaintiesConfig(
            azimuth_sigma=float(unc_raw["azimuth_sigma"]),
            inclination_sigma=float(unc_raw["inclination_sigma"]),
            fin_cant_sigma=float(unc_raw["fin_cant_sigma"]),
            impulse_factor_sigma=float(unc_raw["impulse_factor_sigma"]),
        ),
        acceptance=AcceptanceConfig(
            compliance_threshold=float(acc_raw["compliance_threshold"]),
            buffer_distance=float(acc_raw["buffer_distance"]),
            sm_subsonic_min=float(acc_raw["sm_subsonic_min"]),
            sm_supersonic_min=float(acc_raw["sm_supersonic_min"]),
            coastline_check_scenarios=tuple(
                str(s) for s in (acc_raw.get("coastline_check_scenarios") or [])
            ),
            footprint_check_scenarios=tuple(
                str(s) for s in (acc_raw.get("footprint_check_scenarios") or [])
            ),
            monitor_check_scenarios=tuple(
                str(s) for s in (acc_raw.get("monitor_check_scenarios") or [])
            ),
        ),
    )

    # -- verification (optional)
    ver_raw = raw.get("verification")
    verification: VerificationConfig | None
    if ver_raw is not None:
        verification = VerificationConfig(
            reference_trajectory=_resolve(str(ver_raw["reference_trajectory"])),
            altitude_tolerance=float(ver_raw["altitude_tolerance"]),
            mach_tolerance=float(ver_raw["mach_tolerance"]),
            sm_tolerance=float(ver_raw["sm_tolerance"]),
            mass_tolerance=float(ver_raw["mass_tolerance"]),
            thrust_tolerance=float(ver_raw.get("thrust_tolerance", ver_raw["altitude_tolerance"])),
            drag_tolerance=float(ver_raw.get("drag_tolerance", ver_raw.get("cd_tolerance", ver_raw.get("mach_tolerance", 0.05)))),
            cg_tolerance=float(ver_raw.get("cg_tolerance", ver_raw.get("sm_tolerance", 0.05))),
            cp_tolerance=float(ver_raw.get("cp_tolerance", ver_raw.get("sm_tolerance", 0.05))),
            exceedance_fraction=float(ver_raw.get("exceedance_fraction", 0.0)),
            inclination=float(ver_raw["inclination"]) if "inclination" in ver_raw else None,
        )
    else:
        verification = None

    # -- integrator tolerances (optional, top-level)
    rtol = float(raw.get("rtol", 1.0e-4))
    atol = float(raw.get("atol", 1.0e-8))

    return SimulationConfig(
        vehicle=vehicle,
        site=site,
        launch=launch,
        monte_carlo=monte_carlo,
        verification=verification,
        rtol=rtol,
        atol=atol,
    )


@dataclass(frozen=True)
class BallastItem:
    """A ballast mass added on top of the user-specified wet properties.

    Modelled as a solid cylinder on the vehicle axis. With the default zero
    length and diameter it is a point mass.
    """
    mass: float       # kg
    position: float   # m from nosecone tip — ballast CG
    length: float     # m — axial length of the cylinder
    diameter: float   # m — cylinder diameter


def _parse_ballast(raw: object) -> list[BallastItem]:
    """Parse the optional ``mass.ballast`` list."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("mass.ballast must be a list of {mass_kg, position_mm, ...} entries")
    items = []
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict) or "mass_kg" not in entry or "position_mm" not in entry:
            raise ValueError(f"mass.ballast[{i}] needs mass_kg and position_mm")
        item = BallastItem(
            mass=float(entry["mass_kg"]),
            position=float(entry["position_mm"]) / 1000,
            length=float(entry.get("length_mm", 0.0)) / 1000,
            diameter=float(entry.get("diameter_mm", 0.0)) / 1000,
        )
        if item.mass < 0.0 or item.length < 0.0 or item.diameter < 0.0:
            raise ValueError(f"mass.ballast[{i}] values must be non-negative")
        items.append(item)
    return items


def _add_ballast(
    items: list[BallastItem],
    wet_mass: float,
    wet_cg: float,
    wet_inertia_roll: float,
    wet_inertia_lateral: float,
) -> tuple[float, float, float, float]:
    """Fold ballast into the wet mass, CG and inertias.

    Lateral inertia is moved to the new CG with the parallel-axis theorem;
    each item adds its own solid-cylinder inertia. Ballast is permanent, so
    it ends up in the dry properties as well.
    """
    m_new = wet_mass + sum(b.mass for b in items)
    cg_new = (wet_mass * wet_cg + sum(b.mass * b.position for b in items)) / m_new

    I_lat = wet_inertia_lateral + wet_mass * (wet_cg - cg_new) ** 2
    I_roll = wet_inertia_roll
    for b in items:
        r2 = (b.diameter / 2) ** 2
        I_roll += 0.5 * b.mass * r2
        I_lat += b.mass * (3 * r2 + b.length ** 2) / 12 + b.mass * (b.position - cg_new) ** 2
    return m_new, cg_new, I_roll, I_lat


def _derive_dry_properties(
    propellant: PropellantModel,
    wet_mass: float,
    wet_cg: float,
    wet_inertia_roll: float,
    wet_inertia_lateral: float,
) -> tuple[float, float, float, float]:
    """Derive dry vehicle properties by subtracting propellant from wet.

    Returns ``(m_dry, cg_dry, I_roll_dry, I_lateral_dry)``.
    """
    m_prop_0 = propellant.m_prop_0
    motor_cg = propellant.motor_cg_loaded

    # --- dry mass
    m_dry = wet_mass - m_prop_0
    if m_dry <= 0:
        raise ValueError(
            f"Computed dry mass {m_dry:.3f} kg must be > 0 "
            f"(wet_mass={wet_mass} kg, m_prop={m_prop_0} kg)"
        )

    # --- dry CG
    cg_dry = (wet_mass * wet_cg - m_prop_0 * motor_cg) / m_dry

    # --- dry roll inertia (no PAT needed on symmetry axis)
    I_roll_dry = wet_inertia_roll - propellant.I_roll_prop_0

    # --- dry lateral inertia
    # Step 1: transfer propellant inertia from propellant CG → wet vehicle CG
    d_prop_wet = motor_cg - wet_cg
    I_prop_lat_at_wet_cg = propellant.I_lat_prop_0 + m_prop_0 * d_prop_wet ** 2
    # Step 2: dry lateral inertia about wet vehicle CG
    I_lat_dry_at_wet_cg = wet_inertia_lateral - I_prop_lat_at_wet_cg
    # Step 3: transfer to dry vehicle CG
    d_dry_wet = cg_dry - wet_cg
    I_lateral_dry = I_lat_dry_at_wet_cg - m_dry * d_dry_wet ** 2

    return m_dry, cg_dry, I_roll_dry, I_lateral_dry


def load_vehicle(path: Path | str) -> tuple[Vehicle, PropellantModel]:
    """Parse *path* (vehicle.yaml), load the motor, and return Vehicle + PropellantModel.

    All file paths are resolved relative to the directory containing the
    vehicle.yaml file.  The motor .eng file is loaded and a propellant model
    built automatically.  Dry mass properties are derived from the wet values
    and the propellant model.

    Returns
    -------
    (vehicle, propellant)
    """
    path = Path(path).resolve()
    base_dir = path.parent

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    def _resolve(p: str) -> Path:
        return (base_dir / p).resolve()

    comp_raw = raw["components"]
    fins_raw = comp_raw["fins"]
    mass = raw["mass"]
    recovery_raw = raw.get("recovery") or {}

    def _parse_chute(key: str) -> ParachuteConfig | None:
        r = recovery_raw.get(key)
        if r is None:
            return None
        return ParachuteConfig(
            cd=float(r["cd"]),
            diameter=float(r["diameter_mm"]) / 1000,
            threshold=_parse_threshold(r["threshold"]),
        )

    drogue = _parse_chute("drogue")
    main = _parse_chute("main")
    if drogue is not None and main is None:
        raise ValueError(
            "Recovery configuration error: a drogue parachute is configured but "
            "no main parachute is present. Valid configurations are: both drogue "
            "and main, main only, or neither."
        )

    fins_aero_raw = raw.get("fins_aero_table")
    fins_aero_table: Path | None = _resolve(fins_aero_raw) if fins_aero_raw is not None else None

    geometry = VehicleGeometry(
        diameter=float(raw["body_diameter_mm"]) / 1000,
        nozzle_diameter=float(raw["nozzle_diameter_mm"]) / 1000,
        fin_span=float(fins_raw["span_mm"]) / 1000,
        _nosecone_length=float(comp_raw["nosecone"]["length_mm"]) / 1000,
        _body_tube_length=float(comp_raw["body_tube"]["length_mm"]) / 1000,
        _boattail_length=float(comp_raw["boattail"]["length_mm"]) / 1000,
    )

    # --- Load motor and build propellant model ---
    motor_path = _resolve(raw["motor"])
    motor_data = load_motor(motor_path)

    prop_inner_raw = mass.get("propellant_inner_diameter_mm")
    prop_outer_raw = mass.get("propellant_outer_diameter_mm")
    if prop_inner_raw is None:
        warnings.warn(
            "No propellant_inner_diameter_mm specified; assuming solid cylinder. "
            "Propellant roll inertia will be underestimated for hollow grains."
        )
    if prop_outer_raw is None:
        warnings.warn(
            "No propellant_outer_diameter_mm specified; assuming propellant fills "
            "the full motor diameter (no casing, liner, or insulator)."
        )

    propellant = build_propellant_model(
        motor_data,
        vehicle_length=geometry.length,
        nozzle_area=geometry.nozzle_area,
        propellant_outer_diameter=float(prop_outer_raw) / 1000 if prop_outer_raw is not None else None,
        propellant_inner_diameter=float(prop_inner_raw) / 1000 if prop_inner_raw is not None else None,
    )

    # --- Derive dry properties ---
    wet_mass_val = float(mass["wet_mass_kg"])
    wet_cg_val = float(mass["wet_cg_mm"]) / 1000
    wet_inertia_lateral_val = float(mass["wet_inertia_lateral_kg_m2"])
    wet_inertia_roll_val = float(mass["wet_inertia_roll_kg_m2"])

    ballast = _parse_ballast(mass.get("ballast"))
    if ballast:
        (wet_mass_val, wet_cg_val,
         wet_inertia_roll_val, wet_inertia_lateral_val) = _add_ballast(
            ballast,
            wet_mass_val,
            wet_cg_val,
            wet_inertia_roll_val,
            wet_inertia_lateral_val,
        )

    m_dry, cg_dry, I_roll_dry, I_lateral_dry = _derive_dry_properties(
        propellant,
        wet_mass_val,
        wet_cg_val,
        wet_inertia_roll_val,
        wet_inertia_lateral_val,
    )

    vehicle = Vehicle(
        geometry=geometry,
        recovery=VehicleRecovery(
            drogue=drogue,
            main=main,
        ),
        motor=motor_path,
        aero_tables=_resolve(raw["aero_tables"]),
        fins_aero_table=fins_aero_table,
        wet_mass=wet_mass_val,
        wet_cg=wet_cg_val,
        wet_inertia_lateral=wet_inertia_lateral_val,
        wet_inertia_roll=wet_inertia_roll_val,
        m_dry=m_dry,
        cg_dry=cg_dry,
        I_roll_dry=I_roll_dry,
        I_lateral_dry=I_lateral_dry,
    )

    return vehicle, propellant
