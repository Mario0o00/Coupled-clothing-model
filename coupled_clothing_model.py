"""Coupled JOS3 skin-clothing heat and moisture model.

The module conserves the physiological sweat source across exposed skin,
skin-clothing interface and clothing reservoirs, and returns the resulting
thermal and moisture state to JOS3 through local boundary conditions.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Any, Mapping

from jos3 import JOS3
import jos3.thermoregulation as jos3_thermoregulation
import numpy as np
import pandas as pd

MODEL_VERSION = "1.0.0"


# ============================================================
# 1) Body-part mapping and neighborhood graph
# ============================================================

JOS3_PART_SUFFIX = {
    "head": "Head",
    "neck": "Neck",
    "chest": "Chest",
    "back": "Back",
    "pelvis": "Pelvis",
    "left_shoulder": "LShoulder",
    "left_arm": "LArm",
    "left_hand": "LHand",
    "right_shoulder": "RShoulder",
    "right_arm": "RArm",
    "right_hand": "RHand",
    "left_thigh": "LThigh",
    "left_leg": "LLeg",
    "left_foot": "LFoot",
    "right_thigh": "RThigh",
    "right_leg": "RLeg",
    "right_foot": "RFoot",
}

ALL_BODY_PARTS = list(JOS3_PART_SUFFIX.keys())

DEFAULT_NEIGHBOR_GRAPH = {
    "head": {"neck": 1.0},
    "neck": {"head": 0.05, "chest": 0.45, "back": 0.35, "left_shoulder": 0.075, "right_shoulder": 0.075},
    "chest": {"neck": 0.06, "back": 0.16, "pelvis": 0.52, "left_shoulder": 0.13, "right_shoulder": 0.13},
    "back": {"neck": 0.06, "chest": 0.16, "pelvis": 0.52, "left_shoulder": 0.13, "right_shoulder": 0.13},
    "pelvis": {"chest": 0.10, "back": 0.10, "left_thigh": 0.40, "right_thigh": 0.40},
    "left_shoulder": {"neck": 0.03, "chest": 0.47, "back": 0.25, "left_arm": 0.25},
    "left_arm": {"left_shoulder": 0.50, "left_hand": 0.50},
    "left_hand": {"left_arm": 1.0},
    "right_shoulder": {"neck": 0.03, "chest": 0.47, "back": 0.25, "right_arm": 0.25},
    "right_arm": {"right_shoulder": 0.50, "right_hand": 0.50},
    "right_hand": {"right_arm": 1.0},
    "left_thigh": {"pelvis": 0.16, "left_leg": 0.72, "right_thigh": 0.12},
    "left_leg": {"left_thigh": 0.10, "left_foot": 0.90},
    "left_foot": {"left_leg": 1.0},
    "right_thigh": {"pelvis": 0.16, "right_leg": 0.72, "left_thigh": 0.12},
    "right_leg": {"right_thigh": 0.10, "right_foot": 0.90},
    "right_foot": {"right_leg": 1.0},
}

DEFAULT_BODY_PART_COORDS = {
    # approximate body-part centers in a 2D frontal-plane coordinate system:
    # x: left(-) to right(+), z: downward(0) to upward(+)
    "head": (0.00, 1.85),
    "neck": (0.00, 1.65),
    "chest": (0.00, 1.40),
    "back": (0.00, 1.40),
    "pelvis": (0.00, 1.05),
    "left_shoulder": (-0.28, 1.45),
    "left_arm": (-0.42, 1.15),
    "left_hand": (-0.52, 0.78),
    "right_shoulder": (0.28, 1.45),
    "right_arm": (0.42, 1.15),
    "right_hand": (0.52, 0.78),
    "left_thigh": (-0.12, 0.75),
    "left_leg": (-0.12, 0.38),
    "left_foot": (-0.12, 0.05),
    "right_thigh": (0.12, 0.75),
    "right_leg": (0.12, 0.38),
    "right_foot": (0.12, 0.05),
}


# ============================================================
# 2) Parameters
# ============================================================

@dataclass
class WettingPatchParams:
    # wetting-front / porous transport
    H: float
    phi_e: float
    DeltaS: float
    k: float
    r_eff: float
    rho: float
    mu: float
    sigma: float
    theta_c_deg: float

    # evaporation / gravity / onset
    mdot_e_g_m2_s: float

    n_s: int = 1
    g_parallel: float = 9.81
    n_psi: int = 181
    eps_R: float = 1e-7

    # JOS3 + spillover
    # clothing_coverage_fraction=0 excludes the body part from the clothing model and
    # sets local clothing insulation feedback to zero for that part.
    clothing_coverage_fraction: float = 1.0
    bsa_contact_fraction: float = 0.15
    initial_visible_wet_fraction: float = 0.0

    # Skin-clothing interface geometry. These variables are distinct
    # from bsa_contact_fraction, which remains the clothing wetting-source radius.
    # If geometric_contact_fraction is None, bsa_contact_fraction is used.
    geometric_contact_fraction: float | None = None
    skin_clothing_air_gap_m: float | None = None
    garment_region_role: str = "auto"  # auto / upper / lower / direct / none

    # clothing-temperature / heat-transfer model
    clo_heat_capacity_areal_J_m2_K: float = 220.0
    K_ag_W_m_K: float = 0.026
    L_ag_m: float = 0.003
    eps_skin: float = 0.95
    eps_clo: float = 0.90
    K_c_wet_W_m2_K: float = 15.0
    P_atm_Pa: float = 101325.0
    c_a_J_kg_K: float = 1006.0
    Le: float = 1.0
    dry_sorption_scale: float = 0.002
    dry_desorption_scale: float = 0.35

    # Vapor/sorbed-water storage. This is not only a dry-zone variable:
    # wet cotton still contains pore vapor and fiber-bound/sorbed water.
    # Wet-region vapor capacity is kept very small. True fiber-bound/sorbed water
    # should be represented by a separate Mbound state rather than being lumped into Mvap.
    vapor_capacity_wet_fraction: float = 0.005
    vapor_equilibrium_relaxation: float = 0.03

    # Fiber-bound / sorbed water in cotton.
    # This is a separate physical state from pore vapor Mvap.
    # Equilibrium is calculated with a GAB-type sorption isotherm using water activity.
    # Default values are conservative cotton-like test values:
    # around 7-8% moisture regain near 70%RH and capped near 12% at liquid contact.
    bound_water_Xm_kgkg: float = 0.040
    bound_water_C: float = 6.0
    bound_water_K: float = 0.75
    bound_water_tau_s: float = 600.0
    bound_water_aw_min: float = 0.0
    bound_water_aw_max: float = 0.98

    # Keep fiber-bound water within a cotton-like moisture-regain range.
    # Larger water inventories should remain in Mliq, not be hidden in Mbound.
    bound_water_mr_max_kgkg: float = 0.12

    # Treat Mvap as true pore-vapor water. If enabled, Mvap capacity is computed
    # from saturated vapor density and pore volume instead of a pseudo areal capacity.
    # Bound-water water activity is area-weighted:
    # wet visible area is near liquid contact; dry visible area equilibrates with air RH.
    # solar absorption and porous-fabric vapor transport
    # alpha_clo_solar is lowered from 0.70 to 0.35 for light summer cotton.
    alpha_clo_solar: float = 0.35
    water_vapor_diffusivity_m2_s: float = 2.5e-5
    vapor_tortuosity: float = 2.5
    liquid_tortuosity: float = 2.5

    # Evaporation should be limited by both vapor transport resistance through the fabric
    # and available heat for latent evaporation. This avoids treating wet cotton as an
    # unrestricted free-water surface under solar radiation.
    # physical liquid-holding capacity used for the internal Mliq upper bound
    liquid_holding_saturation: float = 0.90
    liquid_capacity_multiplier: float = 8.00
    direct_to_liquid_fraction: float = 1.0

    # Physical maximum moisture content (MMC) of the worn garment.
    # MMC is defined as maximum retained water mass, not including water that drips.
    # The local MMC is:
    #     MMC_local = dry_mass_areal_g_m2 * mmc_ratio_to_dry_mass * patch_area
    # For a thin summer cotton garment, dry_mass_areal_g_m2 around 150 g/m2 and
    # mmc_ratio_to_dry_mass around 1.5 are used as a default test case.
    dry_mass_areal_g_m2: float = 150.0
    mmc_ratio_to_dry_mass: float = 1.5

    # Measured/empirical relationship for this cotton garment:
    # full visible surface wetting occurs before MMC.
    surface_full_wet_mmc_fraction: float = 0.60

    # In-garment capillary redistribution between adjacent cloth regions.
    # This addresses unrealistic local storage peaks caused by treating each patch
    # as an isolated liquid reservoir except for incoming-sweat spillover.
    # In-plane liquid redistribution uses the same Lucas-Washburn effective
    # imbibition coefficient as cross-thickness contact-film uptake:
    # D_liq = r_eff * sigma * cos(theta) / (2 * mu * liquid_tortuosity).
    liquid_redistribution_substeps: int = 4
    liquid_redistribution_max_fraction_per_substep: float = 0.20

    # Evaporation from a wet textile should depend on how much liquid is actually
    # connected to the visible wet surface. A visibly wetted region is not always an
    # unrestricted saturated free-water surface.
    # CRP/FRP drying transition:
    # S_liq_w is the liquid inventory relative to the liquid mass required to keep
    # the current visible wet area capillary-connected. If S_liq_w >= Scrit, the wet
    # textile surface can be treated as a saturated/constant-rate drying surface.
    # If S_liq_w < Scrit, falling-rate drying is imposed by reducing both the
    # surface vapor activity and the effective evaporation area.
    liquid_connectivity_crit: float = 1.0
    surface_vapor_activity_exponent: float = 1.0
    effective_evap_area_exponent: float = 1.0

    # The contact/source zone can remain visibly supplied during sustained sweating
    # even when instantaneous retained Mliq is small. This uses current-step inflow
    # for source-zone visibility, but does not latch or force Aw to 1.
    vapor_to_liquid_rh_threshold: float = 0.85
    vapor_to_liquid_relaxation: float = 0.12

    # JOS3-led bidirectional coupling (without editing the jos3 package source)
    jos3_coupling_iterations: int = 4
    jos3_ta_feedback_gain: float = 0.10
    jos3_tr_feedback_gain: float = 0.30
    jos3_rh_feedback_gain: float = 25.0

    # stabilization for Tclo integration
    tclo_substeps: int = 12
    tclo_relaxation: float = 0.20
    max_dTclo_per_substep_C: float = 1.0
    cp_liquid_water_J_kg_K: float = 4180.0
    cp_water_vapor_J_kg_K: float = 1850.0

    @property
    def theta_c_rad(self) -> float:
        return math.radians(self.theta_c_deg)

    @property
    def mdot_e(self) -> float:
        return self.mdot_e_g_m2_s / 1000.0

    @property
    def P_c(self) -> float:
        return 2.0 * self.sigma * math.cos(self.theta_c_rad) / self.r_eff



# ============================================================
# 2A) Skin-clothing liquid-water interface
# ============================================================

# Skin-side nodes used by the interface formulation.
DEFAULT_SKIN_SIDE_NODES = (
    "left_shoulder", "right_shoulder", "chest", "back",
    "left_arm", "right_arm", "pelvis",
    "left_thigh", "right_thigh", "left_leg", "right_leg",
)

DEFAULT_SKIN_DOWNWARD_GRAPH: Dict[str, Dict[str, float]] = {
    "left_shoulder": {"chest": 0.45, "back": 0.35, "left_arm": 0.20},
    "right_shoulder": {"chest": 0.45, "back": 0.35, "right_arm": 0.20},
    "chest": {"pelvis": 1.00},
    "back": {"pelvis": 1.00},
    "left_arm": {},
    "right_arm": {},
    "pelvis": {"left_thigh": 0.50, "right_thigh": 0.50},
    "left_thigh": {"left_leg": 1.00},
    "right_thigh": {"right_leg": 1.00},
    "left_leg": {},
    "right_leg": {},
}

SKIN_P_ATM_PA = 101325.0
SKIN_R_DRY_AIR_J_KG_K = 287.058
SKIN_CP_AIR_J_KG_K = 1006.0


@dataclass(frozen=True)
class PsikutaGeometryCoefficients:
    """Linear AGT/CA coefficients from Psikuta et al. (2018), Table 2.

    Air gap thickness (AGT) is predicted in mm and contact area (CA) in %
    from ease allowance (EA) in cm.
    """

    agt_slope_mm_per_cm: float
    agt_intercept_mm: float
    ca_slope_pct_per_cm: float
    ca_intercept_pct: float


PSIKUTA_GEOMETRY_COEFFICIENTS: Dict[str, PsikutaGeometryCoefficients] = {
    "upper_chest": PsikutaGeometryCoefficients(0.1, 4.4, -0.6, 33.8),
    "lower_chest": PsikutaGeometryCoefficients(0.2, 5.0, -1.1, 45.3),
    "abdomen": PsikutaGeometryCoefficients(0.6, 0.2, -0.6, 23.9),
    "upper_anterior_pelvis": PsikutaGeometryCoefficients(0.7, 10.1, -1.2, 23.5),
    "upper_posterior_pelvis": PsikutaGeometryCoefficients(1.0, 11.6, -1.0, 20.0),
    "upper_back": PsikutaGeometryCoefficients(0.0, 3.5, -0.4, 45.5),
    "lower_back": PsikutaGeometryCoefficients(0.3, 8.1, -1.2, 34.0),
    "lumbus": PsikutaGeometryCoefficients(1.1, 7.2, -0.3, 12.0),
    "upper_arm": PsikutaGeometryCoefficients(0.9, 2.9, -1.7, 34.9),
    "lower_arm": PsikutaGeometryCoefficients(1.1, 5.6, -1.0, 18.9),
    "lower_anterior_pelvis": PsikutaGeometryCoefficients(0.3, 4.1, -1.5, 29.3),
    "lower_posterior_pelvis": PsikutaGeometryCoefficients(0.2, 4.1, -1.5, 38.3),
    "anterior_thigh": PsikutaGeometryCoefficients(1.1, -0.6, -4.6, 59.6),
    "posterior_thigh": PsikutaGeometryCoefficients(1.4, 1.3, -3.7, 44.1),
    "shin": PsikutaGeometryCoefficients(1.8, 8.5, -1.5, 17.9),
    "calf": PsikutaGeometryCoefficients(0.7, 7.2, -2.2, 36.3),
}

PSIKUTA_REGION_LANDMARK: Dict[str, str] = {
    "upper_chest": "chest_girth",
    "lower_chest": "chest_girth",
    "abdomen": "waist_girth",
    "upper_anterior_pelvis": "hip_girth",
    "upper_posterior_pelvis": "hip_girth",
    "upper_back": "chest_girth",
    "lower_back": "chest_girth",
    "lumbus": "waist_girth",
    "upper_arm": "biceps_girth",
    "lower_arm": "lower_arm_girth",
    "lower_anterior_pelvis": "hip_girth",
    "lower_posterior_pelvis": "hip_girth",
    "anterior_thigh": "thigh_girth",
    "posterior_thigh": "thigh_girth",
    "shin": "lower_leg_girth",
    "calf": "lower_leg_girth",
}

PSIKUTA_KEY_ALIASES: Dict[str, str] = {
    "chest": "chest_girth",
    "chest_cm": "chest_girth",
    "waist": "waist_girth",
    "waist_cm": "waist_girth",
    "hip": "hip_girth",
    "hips": "hip_girth",
    "hip_cm": "hip_girth",
    "thigh": "thigh_girth",
    "thigh_cm": "thigh_girth",
    "lower_leg": "lower_leg_girth",
    "calf_girth": "lower_leg_girth",
    "calf_cm": "lower_leg_girth",
    "biceps": "biceps_girth",
    "upper_arm_girth": "biceps_girth",
    "upper_arm_cm": "biceps_girth",
    "forearm": "lower_arm_girth",
    "lower_arm": "lower_arm_girth",
    "lower_arm_cm": "lower_arm_girth",
}


@dataclass(frozen=True)
class SkinSideWaterParams:
    """Skin-side liquid-water parameters."""

    skin_holding_capacity_g_m2: float = 10.0
    wet_area_exponent: float = 1.0

    water_vapor_diffusivity_air_m2_s: float = 2.5e-5
    fabric_thickness_m: float = 6.0e-4
    fabric_porosity: float = 0.65
    fabric_tortuosity: float = 2.5
    lewis_number: float = 1.0
    min_air_speed_m_s: float = 0.01

    drainage_tau_s: float = 120.0
    recontact_efficiency: float = 1.0
    drainage_gravity_exponent: float = 1.0
    epsilon: float = 1.0e-12


@dataclass
class SkinSideStepResult:
    reservoir_g: Dict[str, float]
    evaporation_step_g: Dict[str, float]
    drainage_release_step_g: Dict[str, float]
    skin_to_skin_step_g: Dict[str, float]
    routed_to_exposed_skin_step_g: Dict[str, float]
    routed_to_contact_film_step_g: Dict[str, float]
    external_runoff_step_g: Dict[str, float]
    wet_fraction: Dict[str, float]
    evaporation_potential_g_s: Dict[str, float]
    mass_balance_residual_g: float


@dataclass(frozen=True)
class ContactFilmParams:
    """Skin-fabric contact-film parameters."""

    hydraulic_contact_exponent: float = 1.12
    hydraulic_contact_scale: float = 1.0
    min_hydraulic_contact_fraction: float = 0.0

    film_holding_capacity_g_m2: float = 3.0
    film_wet_area_exponent: float = 1.0

    overflow_release_tau_s: float = 60.0
    overflow_to_skin_fraction: float = 1.0
    epsilon: float = 1.0e-12


@dataclass
class ContactFilmStepResult:
    reservoir_g: Dict[str, float]
    effective_contact_fraction: Dict[str, float]
    base_noncontact_source_g_s: Dict[str, float]
    evaporation_potential_g_s: Dict[str, float]
    evaporation_step_g: Dict[str, float]
    uptake_to_clothing_step_g: Dict[str, float]
    overflow_to_skin_step_g: Dict[str, float]
    external_runoff_step_g: Dict[str, float]


@dataclass
class SkinClothingInterfaceConfig:
    """Configuration for the skin-clothing water-transfer boundary."""

    skin_params: SkinSideWaterParams = field(default_factory=SkinSideWaterParams)
    contact_params: ContactFilmParams = field(default_factory=ContactFilmParams)
    upper_skin_nodes: tuple[str, ...] = DEFAULT_SKIN_SIDE_NODES
    downward_graph: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_SKIN_DOWNWARD_GRAPH)
    )
    # Optional boundary maps. When omitted, values are read from patch settings.
    geometric_contact_fraction_by_part: Dict[str, float] | None = None
    air_gap_m_by_part: Dict[str, float] | None = None
    upper_role_area_m2_by_part: Dict[str, float] | None = None
    garment_region_role_by_part: Dict[str, str] | None = None
    # Literature-derived interface geometry. If ease allowances or paired
    # garment/body girths are provided, Psikuta et al. (2018) Table 2 is used to
    # compute contact area fraction and air gap thickness by body region. If
    # these inputs are omitted, the explicit maps above are used.
    psikuta_ease_allowance_cm_by_region: Dict[str, float] | None = None
    psikuta_garment_girth_cm_by_region: Dict[str, float] | None = None
    psikuta_body_girth_cm_by_region: Dict[str, float] | None = None

    lower_waist_node: str = "pelvis"
    lower_waist_ease_cm: float = 8.0
    lower_pelvis_contact_fraction: float | None = None



@dataclass
class SkinClothingInterfaceStepResult:
    contact_film_g: Dict[str, float]
    skin_reservoir_g: Dict[str, float]
    clothing_input_g_s: Dict[str, float]
    contact: ContactFilmStepResult | None
    skin: SkinSideStepResult | None
    routed_lower_step_g: Dict[str, float]
    combined_mass_balance_residual_g: float



# ============================================================
# 2B) Exposed-skin liquid-water network and JOS3 sweat command
# ============================================================

# Official JOS-3 local sweating-distribution and warm/cold receptor weights.
# These arrays follow the 17-part JOS3 ordering used by JOS3_PART_SUFFIX.
JOS3_SKIN_SWEAT_DISTRIBUTION = np.array([
    0.064, 0.017, 0.146, 0.129, 0.206,
    0.051, 0.026, 0.0155, 0.051, 0.026, 0.0155,
    0.073, 0.036, 0.0175, 0.073, 0.036, 0.0175,
], dtype=float)

JOS3_SKIN_RECEPTOR_WEIGHTS = np.array([
    0.0549, 0.0146, 0.1492, 0.1321, 0.2122,
    0.0227, 0.0117, 0.0923, 0.0227, 0.0117, 0.0923,
    0.0501, 0.0251, 0.0167, 0.0501, 0.0251, 0.0167,
], dtype=float)

JOS3_SWEAT_LATENT_HEAT_J_G = 2418.0

DEFAULT_EXPOSED_SKIN_DOWNWARD_GRAPH: Dict[str, Dict[str, float]] = {
    "head": {"neck": 1.0},
    "neck": {"chest": 0.40, "back": 0.35, "left_shoulder": 0.125, "right_shoulder": 0.125},
    "left_shoulder": {"left_arm": 1.0},
    "right_shoulder": {"right_arm": 1.0},
    "chest": {"pelvis": 1.0},
    "back": {"pelvis": 1.0},
    "pelvis": {"left_thigh": 0.50, "right_thigh": 0.50},
    "left_arm": {"left_hand": 1.0},
    "right_arm": {"right_hand": 1.0},
    "left_thigh": {"left_leg": 1.0},
    "right_thigh": {"right_leg": 1.0},
    "left_leg": {"left_foot": 1.0},
    "right_leg": {"right_foot": 1.0},
    "left_hand": {},
    "right_hand": {},
    "left_foot": {},
    "right_foot": {},
}


@dataclass(frozen=True)
class ExposedSkinWaterParams:
    """Parameters for liquid sweat retained on exposed skin."""

    skin_holding_capacity_g_m2: float = 10.0
    wet_area_exponent: float = 1.0
    evaporation_gain: float = 1.0
    drainage_tau_s: float = 120.0
    recontact_efficiency: float = 1.0
    min_exposed_area_m2: float = 1.0e-10
    epsilon: float = 1.0e-12


@dataclass
class ExposedSkinWaterConfig:
    """Configuration for the exposed-skin surface-water network."""

    params: ExposedSkinWaterParams = field(default_factory=ExposedSkinWaterParams)
    downward_graph: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_EXPOSED_SKIN_DOWNWARD_GRAPH)
    )
    # A zero-area neck node conservatively routes head runoff toward the upper
    # clothing without introducing artificial storage or loss.
    virtual_transit_nodes: tuple[str, ...] = ("neck",)


@dataclass
class ExposedSkinWaterStepResult:
    reservoir_g: Dict[str, float]
    exposed_area_m2: Dict[str, float]
    source_rate_g_s: Dict[str, float]
    evaporation_potential_g_s: Dict[str, float]
    evaporation_step_g: Dict[str, float]
    wet_fraction: Dict[str, float]
    drainage_release_step_g: Dict[str, float]
    skin_to_skin_step_g: Dict[str, float]
    routed_to_skin_side_step_g: Dict[str, float]
    routed_to_contact_film_step_g: Dict[str, float]
    external_runoff_step_g: Dict[str, float]
    mass_balance_residual_g: float


def jos3_prelimit_sweat_command_g_s(model, parts: List[str] | None = None) -> Dict[str, float]:
    """Reconstruct the official JOS3 pre-evaporative-limit sweat command.

    JOS3 first calculates a local sweating heat-equivalent command and later
    limits its effective evaporation by local ``Emax``. This function reproduces
    the command before that limitation and converts W to g/s using 2418 J/g.
    """
    parts = ALL_BODY_PARTS if parts is None else list(parts)
    if len(parts) != 17:
        raise ValueError("JOS3 prelimit command requires the standard 17 body parts.")

    tcr = np.asarray(model.Tcr, dtype=float).reshape(-1)
    tsk = np.asarray(model.Tsk, dtype=float).reshape(-1)
    setpt_cr = np.asarray(model.setpt_cr, dtype=float).reshape(-1)
    setpt_sk = np.asarray(model.setpt_sk, dtype=float).reshape(-1)
    if min(len(tcr), len(tsk), len(setpt_cr), len(setpt_sk)) != 17:
        raise ValueError("Unexpected JOS3 body-array length while reconstructing sweat command.")

    err_cr = tcr - setpt_cr
    err_sk = tsk - setpt_sk
    wrms = float(np.sum(np.maximum(err_sk, 0.0) * JOS3_SKIN_RECEPTOR_WEIGHTS))
    clds = float(np.sum(-np.minimum(err_sk, 0.0) * JOS3_SKIN_RECEPTOR_WEIGHTS))
    bsa_rate = float(getattr(model, "_bsa_rate", 1.0))
    sig_sweat = max(371.2 * float(err_cr[0]) + 33.64 * (wrms - clds), 0.0) * bsa_rate

    age = float(getattr(model, "_age", 20.0))
    if age < 60.0:
        age_factor = np.ones(17, dtype=float)
    else:
        age_factor = np.array([
            0.69, 0.69, 0.59, 0.52, 0.40,
            0.75, 0.75, 0.75, 0.75, 0.75, 0.75,
            0.40, 0.40, 0.40, 0.40, 0.40, 0.40,
        ], dtype=float)

    command_W = (
        JOS3_SKIN_SWEAT_DISTRIBUTION
        * sig_sweat
        * age_factor
        * np.power(2.0, err_sk / 10.0)
    )
    command_g_s = np.maximum(command_W / JOS3_SWEAT_LATENT_HEAT_J_G, 0.0)
    return {p: float(command_g_s[i]) for i, p in enumerate(parts)}


def jos3_pre_step_evaporation_components_W(model, parts: List[str] | None = None) -> Dict[str, Dict[str, float]]:
    """Return JOS3 pre-step Esk, Emax and effective Esweat for each part.

    This calls the installed JOS3 thermoregulation function using the same
    physiological state and boundary values that will be used by ``simulate``.
    It therefore provides a time-aligned heat-balance reference for the external
    ``ex_q`` correction.
    """
    parts = ALL_BODY_PARTS if parts is None else list(parts)
    err_cr = np.asarray(model.Tcr, dtype=float) - np.asarray(model.setpt_cr, dtype=float)
    err_sk = np.asarray(model.Tsk, dtype=float) - np.asarray(model.setpt_sk, dtype=float)
    wet, e_sk, e_max, e_sweat = jos3_thermoregulation.evaporation(
        err_cr,
        err_sk,
        np.asarray(model.Tsk, dtype=float),
        np.asarray(getattr(model, "_ta", model.Ta), dtype=float),
        np.asarray(getattr(model, "_rh", model.RH), dtype=float),
        np.asarray(model.Ret, dtype=float),
        float(getattr(model, "_height", 1.72)),
        float(getattr(model, "_weight", 74.43)),
        str(getattr(model, "_bsa_equation", "dubois")),
        float(getattr(model, "_age", 20.0)),
    )
    arrays = {
        "wet": np.asarray(wet, dtype=float),
        "e_sk_W": np.asarray(e_sk, dtype=float),
        "e_max_W": np.asarray(e_max, dtype=float),
        "e_sweat_W": np.asarray(e_sweat, dtype=float),
    }
    out: Dict[str, Dict[str, float]] = {}
    for i, part in enumerate(parts):
        out[part] = {k: float(v[i]) for k, v in arrays.items()}
        out[part]["e_diffusion_W"] = float(arrays["e_sk_W"][i] - arrays["e_sweat_W"][i])
    return out


def apply_jos3_skin_latent_correction_W(
    model,
    parts: List[str],
    correction_W_by_part: Mapping[str, float],
) -> np.ndarray:
    """Apply a temporary heat gain/loss to JOS3 skin nodes via ``ex_q``.

    JOS3 subtracts ``Esk`` in its skin-node source vector and then adds ``ex_q``.
    Therefore ``correction = Esweat_JOS3 - Eactual_target`` preserves JOS3's
    insensible diffusion while replacing the sweating-related latent term.
    The returned array is the original ``ex_q`` and must be restored after the
    integration step so the correction does not leak into the next step.
    """
    try:
        from jos3 import matrix as jos3_matrix
    except Exception as exc:  # pragma: no cover
        raise ImportError("Cannot import jos3.matrix for skin-node mapping.") from exc
    original = np.asarray(model.ex_q, dtype=float).copy()
    updated = original.copy()
    skin_idx = np.asarray(jos3_matrix.INDEX["skin"], dtype=int).reshape(-1)
    if len(skin_idx) != len(parts):
        raise ValueError(f"Expected {len(parts)} JOS3 skin nodes, found {len(skin_idx)}.")
    for i, part in enumerate(parts):
        updated[int(skin_idx[i])] += float(correction_W_by_part.get(part, 0.0))
    model.ex_q = updated
    return original


def resolve_latent_correction_W(
    jos3_effective_sweat_W: float,
    requested_target_g_s: float,
    max_abs_correction_W: float,
) -> tuple[float, float, float, bool]:
    """Resolve requested versus actually applied sweating-latent correction.

    Returns ``(requested_correction_W, applied_correction_W,
    effective_applied_target_g_s, was_clipped)`` and preserves the exact identity

        Esweat_JOS3 - correction_applied = target_applied * L_v.

    This identity is essential for a correct fixed-point residual when a safety
    correction limit is active.
    """
    e_sweat = max(float(jos3_effective_sweat_W), 0.0)
    requested_target = max(float(requested_target_g_s), 0.0)
    requested_corr = e_sweat - requested_target * JOS3_SWEAT_LATENT_HEAT_J_G
    limit = max(float(max_abs_correction_W), 0.0)
    applied_corr = (
        float(np.clip(requested_corr, -limit, limit))
        if limit > 0.0 else float(requested_corr)
    )
    applied_target = max(
        (e_sweat - applied_corr) / JOS3_SWEAT_LATENT_HEAT_J_G,
        0.0,
    )
    clipped = abs(applied_corr - requested_corr) > 1.0e-12
    return float(requested_corr), float(applied_corr), float(applied_target), bool(clipped)


def exposed_skin_evaporation_potential_g_s(
    reservoir_g: float,
    exposed_area_m2: float,
    t_skin_c: float,
    t_air_c: float,
    rh_pct: float,
    air_speed_m_s: float,
    params: ExposedSkinWaterParams,
    external_cap_g_s: float | None = None,
) -> tuple[float, float]:
    """Potential evaporation from liquid water on an uncovered skin surface."""
    area = max(float(exposed_area_m2), 0.0)
    hold = max(float(params.skin_holding_capacity_g_m2) * area, params.epsilon)
    if area <= params.min_exposed_area_m2:
        return 0.0, 0.0
    wet_fraction = min(
        max(float(reservoir_g) / hold, 0.0) ** max(float(params.wet_area_exponent), params.epsilon),
        1.0,
    )
    h_m = skin_side_boundary_mass_transfer_coefficient_m_s(
        t_skin_c=t_skin_c,
        t_air_c=t_air_c,
        rh_pct=rh_pct,
        air_speed_m_s=air_speed_m_s,
    )
    w_skin = skin_side_humidity_ratio_kg_kg(t_skin_c, 100.0)
    w_air = skin_side_humidity_ratio_kg_kg(t_air_c, rh_pct)
    delta_w = max(w_skin - w_air, 0.0)
    rho_da = skin_side_dry_air_density_kg_m3(t_air_c, rh_pct)
    rate = (
        area * wet_fraction * rho_da * delta_w * h_m * 1000.0
        * max(float(params.evaporation_gain), 0.0)
    )
    if external_cap_g_s is not None and math.isfinite(float(external_cap_g_s)):
        rate = min(rate, max(float(external_cap_g_s), 0.0))
    return max(float(rate), 0.0), float(wet_fraction)


def advance_exposed_skin_water_one_step(
    parts: List[str],
    reservoir_state_g: Mapping[str, float],
    anatomical_sweat_source_g_s: Mapping[str, float],
    local_bsa_m2: Mapping[str, float],
    clothing_coverage_fraction: Mapping[str, float],
    t_skin_c: float | Mapping[str, float],
    t_air_c: float | Mapping[str, float],
    rh_pct: float | Mapping[str, float],
    air_speed_m_s: float | Mapping[str, float],
    dt_s: float,
    config: ExposedSkinWaterConfig,
    downstream_contact_fraction: Mapping[str, float] | None = None,
    interface_nodes: set[str] | None = None,
    external_evaporation_cap_g_s_by_part: Mapping[str, float] | None = None,
) -> ExposedSkinWaterStepResult:
    """Advance exposed-skin storage, evaporation and gravity routing."""
    dt = max(float(dt_s), 0.0)
    params = config.params
    m0 = {p: max(float(reservoir_state_g.get(p, 0.0)), 0.0) for p in parts}
    m = dict(m0)
    cov = {
        p: min(max(float(clothing_coverage_fraction.get(p, 0.0)), 0.0), 1.0)
        for p in parts
    }
    exposed_area = {
        p: max(float(local_bsa_m2.get(p, 0.0)) * (1.0 - cov[p]), 0.0)
        for p in parts
    }
    source_rate = {
        p: max(float(anatomical_sweat_source_g_s.get(p, 0.0)), 0.0) * (1.0 - cov[p])
        for p in parts
    }
    source_step = {p: source_rate[p] * dt for p in parts}
    for p in parts:
        m[p] += source_step[p]

    evap_potential = {p: 0.0 for p in parts}
    evap_step = {p: 0.0 for p in parts}
    wet_fraction = {p: 0.0 for p in parts}
    for p in parts:
        cap = None if external_evaporation_cap_g_s_by_part is None else external_evaporation_cap_g_s_by_part.get(p)
        pot, fw = exposed_skin_evaporation_potential_g_s(
            reservoir_g=m[p],
            exposed_area_m2=exposed_area[p],
            t_skin_c=_part_value(t_skin_c, p),
            t_air_c=_part_value(t_air_c, p),
            rh_pct=_part_value(rh_pct, p),
            air_speed_m_s=_part_value(air_speed_m_s, p),
            params=params,
            external_cap_g_s=cap,
        )
        evap_potential[p] = pot
        wet_fraction[p] = fw
        e = min(m[p], pot * dt)
        m[p] -= e
        evap_step[p] = e

    release_fraction = 1.0 - math.exp(-dt / max(float(params.drainage_tau_s), params.epsilon))
    release = {p: 0.0 for p in parts}
    for p in parts:
        hold = max(float(params.skin_holding_capacity_g_m2) * exposed_area[p], 0.0)
        excess = max(m[p] - hold, 0.0)
        r = min(m[p], excess * release_fraction)
        m[p] -= r
        release[p] = r

    incoming_exposed = {p: 0.0 for p in parts}
    skin_to_skin = {p: 0.0 for p in parts}
    routed_to_ss = {p: 0.0 for p in parts}
    routed_to_cf = {p: 0.0 for p in parts}
    external = {p: 0.0 for p in parts}
    eta_recontact = min(max(float(params.recontact_efficiency), 0.0), 1.0)
    cf_map = {} if downstream_contact_fraction is None else downstream_contact_fraction
    interface_set = set() if interface_nodes is None else set(interface_nodes)

    transit_nodes = set(config.virtual_transit_nodes)

    def route_release(origin: str, amount_in: float, depth: int = 0) -> None:
        """Route a released water parcel without creating or destroying mass.

        Zero-area virtual nodes pass water onward in the same time step. The
        depth guard prevents malformed cyclic user graphs from recursing
        indefinitely.
        """
        if amount_in <= params.epsilon:
            return
        if depth > len(parts) + 2:
            external[origin] += amount_in
            return
        nbrs = gravity_weighted_body_part_edges(
            origin=origin,
            graph=config.downward_graph,
            available_nodes=set(m.keys()),
            coords=DEFAULT_BODY_PART_COORDS,
            exponent=1.0,
            epsilon=params.epsilon,
        )
        if not nbrs:
            external[origin] += amount_in
            return
        for dst, w in nbrs.items():
            amount = amount_in * w
            dst_cov = cov[dst]
            dst_exposed_fraction = 1.0 - dst_cov
            to_covered = amount * dst_cov
            to_exposed = amount * dst_exposed_fraction
            uncaptured = 0.0

            if to_covered > params.epsilon:
                if dst in interface_set:
                    f_hyd = min(max(float(cf_map.get(dst, 0.0)), 0.0), 1.0)
                    to_cf = to_covered * f_hyd * eta_recontact
                    to_ss = to_covered - to_cf
                    routed_to_cf[dst] += to_cf
                    routed_to_ss[dst] += to_ss
                    skin_to_skin[origin] += to_ss
                else:
                    uncaptured += to_covered

            if to_exposed > params.epsilon:
                if exposed_area[dst] > params.min_exposed_area_m2:
                    incoming_exposed[dst] += to_exposed
                    skin_to_skin[origin] += to_exposed
                elif (
                    dst in transit_nodes
                    and config.downward_graph.get(dst)
                ):
                    # Record the anatomical transfer, then pass the parcel
                    # through the zero-area junction without artificial storage.
                    skin_to_skin[origin] += to_exposed
                    route_release(dst, to_exposed, depth + 1)
                else:
                    uncaptured += to_exposed
            external[origin] += max(uncaptured, 0.0)

    for src in parts:
        route_release(src, release[src], 0)

    for p in parts:
        m[p] += incoming_exposed[p]

    residual = (
        sum(m0.values()) + sum(source_step.values())
        - sum(evap_step.values()) - sum(routed_to_ss.values()) - sum(routed_to_cf.values())
        - sum(external.values()) - sum(m.values())
    )
    return ExposedSkinWaterStepResult(
        reservoir_g=m,
        exposed_area_m2=exposed_area,
        source_rate_g_s=source_rate,
        evaporation_potential_g_s=evap_potential,
        evaporation_step_g=evap_step,
        wet_fraction=wet_fraction,
        drainage_release_step_g=release,
        skin_to_skin_step_g=skin_to_skin,
        routed_to_skin_side_step_g=routed_to_ss,
        routed_to_contact_film_step_g=routed_to_cf,
        external_runoff_step_g=external,
        mass_balance_residual_g=float(residual),
    )


def _part_value(value: float | Mapping[str, float], part: str) -> float:
    if isinstance(value, Mapping):
        return float(value.get(part, 0.0))
    return float(value)


def skin_side_saturation_vapor_pressure_pa(temp_c: float) -> float:
    t = float(temp_c)
    return 610.78 * math.exp(17.2694 * t / (t + 237.3))


def skin_side_humidity_ratio_kg_kg(
    temp_c: float,
    rh_pct: float,
    pressure_pa: float = SKIN_P_ATM_PA,
) -> float:
    rh = min(max(float(rh_pct) / 100.0, 0.0), 0.999999)
    p_v = rh * skin_side_saturation_vapor_pressure_pa(float(temp_c))
    return 0.62198 * p_v / max(float(pressure_pa) - p_v, 1.0)


def skin_side_dry_air_density_kg_m3(
    temp_c: float,
    rh_pct: float,
    pressure_pa: float = SKIN_P_ATM_PA,
) -> float:
    rh = min(max(float(rh_pct) / 100.0, 0.0), 0.999999)
    p_v = rh * skin_side_saturation_vapor_pressure_pa(float(temp_c))
    p_da = max(float(pressure_pa) - p_v, 1.0)
    return p_da / (SKIN_R_DRY_AIR_J_KG_K * (float(temp_c) + 273.15))


def skin_side_mixed_convection_hc_w_m2k(
    t_skin_c: float,
    t_air_c: float,
    air_speed_m_s: float,
    min_air_speed_m_s: float = 0.01,
) -> float:
    natural = 2.38 * abs(float(t_skin_c) - float(t_air_c)) ** 0.25
    forced = 12.1 * math.sqrt(max(float(air_speed_m_s), float(min_air_speed_m_s)))
    return max(natural, forced)


def skin_side_boundary_mass_transfer_coefficient_m_s(
    t_skin_c: float,
    t_air_c: float,
    rh_pct: float,
    air_speed_m_s: float,
    lewis_number: float = 1.0,
    min_air_speed_m_s: float = 0.01,
) -> float:
    rho_da = skin_side_dry_air_density_kg_m3(t_air_c, rh_pct)
    h_c = skin_side_mixed_convection_hc_w_m2k(
        t_skin_c, t_air_c, air_speed_m_s, min_air_speed_m_s
    )
    return h_c / max(
        rho_da * SKIN_CP_AIR_J_KG_K * float(lewis_number) ** (2.0 / 3.0),
        1.0e-12,
    )


def dynamic_wet_fraction(
    reservoir_g: float,
    noncontact_area_m2: float,
    params: SkinSideWaterParams,
) -> float:
    area = max(float(noncontact_area_m2), 0.0)
    if area <= params.epsilon or reservoir_g <= 0.0:
        return 0.0
    m_hold = max(float(params.skin_holding_capacity_g_m2) * area, params.epsilon)
    ratio = max(float(reservoir_g) / m_hold, 0.0)
    return min(
        max(
            1.0 - math.exp(-(ratio ** max(float(params.wet_area_exponent), params.epsilon))),
            0.0,
        ),
        1.0,
    )


def skin_evaporation_potential_g_s(
    reservoir_g: float,
    noncontact_area_m2: float,
    air_gap_m: float,
    t_skin_c: float,
    t_air_c: float,
    rh_pct: float,
    air_speed_m_s: float,
    params: SkinSideWaterParams,
    external_evaporation_cap_g_s: float | None = None,
) -> tuple[float, float, Dict[str, float]]:
    area = max(float(noncontact_area_m2), 0.0)
    f_wet = dynamic_wet_fraction(reservoir_g, area, params)
    if area <= params.epsilon or f_wet <= 0.0:
        return 0.0, f_wet, {
            "R_boundary_s_m": math.nan,
            "R_gap_s_m": math.nan,
            "R_fabric_s_m": math.nan,
            "conductance_total_m_s": 0.0,
        }

    h_m = skin_side_boundary_mass_transfer_coefficient_m_s(
        t_skin_c=t_skin_c,
        t_air_c=t_air_c,
        rh_pct=rh_pct,
        air_speed_m_s=air_speed_m_s,
        lewis_number=params.lewis_number,
        min_air_speed_m_s=params.min_air_speed_m_s,
    )
    d_v = max(float(params.water_vapor_diffusivity_air_m2_s), params.epsilon)
    r_boundary = 1.0 / max(h_m, params.epsilon)
    r_gap = max(float(air_gap_m), 0.0) / d_v
    d_eff_fabric = (
        d_v
        * max(float(params.fabric_porosity), params.epsilon)
        / max(float(params.fabric_tortuosity), params.epsilon)
    )
    r_fabric = max(float(params.fabric_thickness_m), 0.0) / max(
        d_eff_fabric, params.epsilon
    )

    conductance_series = 1.0 / max(r_boundary + r_gap + r_fabric, params.epsilon)
    conductance_total = conductance_series

    w_skin_sat = skin_side_humidity_ratio_kg_kg(t_skin_c, 100.0)
    w_air = skin_side_humidity_ratio_kg_kg(t_air_c, rh_pct)
    delta_w = max(w_skin_sat - w_air, 0.0)
    rho_da = skin_side_dry_air_density_kg_m3(t_air_c, rh_pct)
    mdot_g_s = area * f_wet * rho_da * delta_w * conductance_total * 1000.0
    if external_evaporation_cap_g_s is not None and math.isfinite(
        float(external_evaporation_cap_g_s)
    ):
        mdot_g_s = min(mdot_g_s, max(float(external_evaporation_cap_g_s), 0.0))

    return max(mdot_g_s, 0.0), f_wet, {
        "R_boundary_s_m": r_boundary,
        "R_gap_s_m": r_gap,
        "R_fabric_s_m": r_fabric,
        "conductance_total_m_s": conductance_total,
        "delta_humidity_ratio_kg_kg": delta_w,
    }


def _psikuta_key(key: str) -> str:
    out = str(key).strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in out:
        out = out.replace("__", "_")
    return PSIKUTA_KEY_ALIASES.get(out, out)


def _normalize_psikuta_map(values: Mapping[str, float] | None) -> Dict[str, float]:
    if not values:
        return {}
    return {
        _psikuta_key(k): float(v)
        for k, v in values.items()
        if v is not None and math.isfinite(float(v))
    }


def _psikuta_region_weights_for_part(
    part: str,
    garment_role: str = "auto",
) -> tuple[tuple[str, float], ...]:
    """Map JOS3 body parts to Psikuta et al. body-region regressions."""

    p = str(part)
    role = str(garment_role or "auto").strip().lower()
    if p in {"left_shoulder", "right_shoulder"}:
        return (("upper_chest", 0.50), ("upper_back", 0.50))
    if p == "chest":
        return (("upper_chest", 0.40), ("lower_chest", 0.40), ("abdomen", 0.20))
    if p == "back":
        return (("upper_back", 0.40), ("lower_back", 0.40), ("lumbus", 0.20))
    if p == "pelvis":
        if role in {"lower", "bottom", "pants", "shorts"}:
            return (("lower_anterior_pelvis", 0.50), ("lower_posterior_pelvis", 0.50))
        return (("upper_anterior_pelvis", 0.50), ("upper_posterior_pelvis", 0.50))
    if p in {"left_arm", "right_arm"}:
        return (("upper_arm", 0.50), ("lower_arm", 0.50))
    if p in {"left_thigh", "right_thigh"}:
        return (("anterior_thigh", 0.50), ("posterior_thigh", 0.50))
    if p in {"left_leg", "right_leg"}:
        return (("shin", 0.50), ("calf", 0.50))
    return ()


def _psikuta_ease_for_region(
    region: str,
    ease_map: Mapping[str, float],
    garment_girth_map: Mapping[str, float],
    body_girth_map: Mapping[str, float],
) -> float | None:
    region_key = _psikuta_key(region)
    landmark = PSIKUTA_REGION_LANDMARK.get(region_key)
    for key in (region_key, landmark):
        if key and key in ease_map:
            return float(ease_map[key])
    for key in (region_key, landmark):
        if key and key in garment_girth_map and key in body_girth_map:
            return float(garment_girth_map[key]) - float(body_girth_map[key])
    return None


def predict_psikuta_region_geometry(
    region: str,
    ease_allowance_cm: float,
) -> tuple[float, float]:
    """Return contact fraction and air gap (m) from Psikuta et al. Table 2."""

    region_key = _psikuta_key(region)
    coeff = PSIKUTA_GEOMETRY_COEFFICIENTS[region_key]
    ea = float(ease_allowance_cm)
    agt_mm = coeff.agt_slope_mm_per_cm * ea + coeff.agt_intercept_mm
    ca_pct = coeff.ca_slope_pct_per_cm * ea + coeff.ca_intercept_pct
    contact_fraction = min(max(ca_pct / 100.0, 0.0), 1.0)
    air_gap_m = max(agt_mm, 0.0) / 1000.0
    return contact_fraction, air_gap_m


def predict_psikuta_part_geometry(
    part: str,
    garment_role: str,
    ease_allowance_cm_by_region: Mapping[str, float] | None = None,
    garment_girth_cm_by_region: Mapping[str, float] | None = None,
    body_girth_cm_by_region: Mapping[str, float] | None = None,
) -> tuple[float, float] | None:
    """Return weighted JOS3-part contact fraction and air gap from garment size.

    The function returns None when the required ease allowance is not available
    for any Psikuta region mapped to the requested body part.
    """

    ease_map = _normalize_psikuta_map(ease_allowance_cm_by_region)
    garment_map = _normalize_psikuta_map(garment_girth_cm_by_region)
    body_map = _normalize_psikuta_map(body_girth_cm_by_region)
    weighted_contact = 0.0
    weighted_gap = 0.0
    weight_sum = 0.0
    for region, weight in _psikuta_region_weights_for_part(part, garment_role):
        ease = _psikuta_ease_for_region(region, ease_map, garment_map, body_map)
        if ease is None:
            continue
        contact, gap = predict_psikuta_region_geometry(region, ease)
        w = max(float(weight), 0.0)
        weighted_contact += w * contact
        weighted_gap += w * gap
        weight_sum += w
    if weight_sum <= 0.0:
        return None
    return weighted_contact / weight_sum, weighted_gap / weight_sum


def gravity_weighted_body_part_edges(
    origin: str,
    graph: Mapping[str, Mapping[str, float]],
    available_nodes: set[str],
    coords: Mapping[str, tuple[float, float]] = DEFAULT_BODY_PART_COORDS,
    exponent: float = 1.0,
    epsilon: float = 1.0e-12,
) -> Dict[str, float]:
    """Normalize graph edges by positive gravity projection.

    The base graph defines anatomically possible transfer paths. The gravity
    multiplier is the positive vertical drop divided by path length, so a
    steeper downward edge receives stronger liquid-water routing.
    """

    raw = {
        q: max(float(w), 0.0)
        for q, w in graph.get(origin, {}).items()
        if q in available_nodes and float(w) > 0.0
    }
    if not raw:
        return {}
    x0, z0 = coords.get(origin, (0.0, 0.0))
    weighted: Dict[str, float] = {}
    for q, w in raw.items():
        x1, z1 = coords.get(q, (x0, z0))
        dx = float(x1) - float(x0)
        dz_down = max(float(z0) - float(z1), 0.0)
        distance = math.hypot(dx, dz_down)
        gravity_projection = dz_down / max(distance, epsilon)
        weighted[q] = w * (gravity_projection ** max(float(exponent), epsilon))
    total = sum(weighted.values())
    if total <= epsilon:
        return {}
    return {q: w / total for q, w in weighted.items()}


def gravity_weighted_downstream_edges(
    origin: str,
    graph: Mapping[str, Mapping[str, float]],
    available_nodes: set[str],
    params: SkinSideWaterParams,
    coords: Mapping[str, tuple[float, float]] = DEFAULT_BODY_PART_COORDS,
) -> Dict[str, float]:
    """Return normalized drainage-edge weights with optional gravity projection.

    The base graph defines anatomically admissible runoff paths. When gravity
    weighting is enabled, each edge is multiplied by the positive projection of
    the edge direction onto gravity, i.e. vertical drop divided by path length.
    This preserves the graph topology while giving steeper downward routes a
    stronger liquid-water driving tendency.
    """

    raw = {
        q: max(float(w), 0.0)
        for q, w in graph.get(origin, {}).items()
        if q in available_nodes and float(w) > 0.0
    }
    if not raw:
        return {}
    return gravity_weighted_body_part_edges(
        origin=origin,
        graph=graph,
        available_nodes=available_nodes,
        coords=coords,
        exponent=params.drainage_gravity_exponent,
        epsilon=params.epsilon,
    )


def step_skin_side_network(
    reservoir_g: Mapping[str, float],
    noncontact_source_g_s: Mapping[str, float],
    noncontact_area_m2: Mapping[str, float],
    clothing_coverage_fraction: Mapping[str, float] | None,
    air_gap_m: Mapping[str, float],
    downstream_contact_fraction: Mapping[str, float] | None,
    downward_graph: Mapping[str, Mapping[str, float]],
    lower_waist_node: str,
    lower_waist_ease_cm: float,
    lower_pelvis_contact_fraction: float,
    t_skin_c: float | Mapping[str, float],
    t_air_c: float | Mapping[str, float],
    rh_pct: float | Mapping[str, float],
    air_speed_m_s: float | Mapping[str, float],
    dt_s: float,
    params: SkinSideWaterParams,
    external_evaporation_cap_g_s_by_part: Mapping[str, float] | None = None,
) -> SkinSideStepResult:
    parts = list(reservoir_g.keys())
    m0 = {p: max(float(reservoir_g.get(p, 0.0)), 0.0) for p in parts}
    m = dict(m0)
    source_step = {
        p: max(float(noncontact_source_g_s.get(p, 0.0)), 0.0) * float(dt_s)
        for p in parts
    }
    for p in parts:
        m[p] += source_step[p]

    evap_step = {p: 0.0 for p in parts}
    evap_pot = {p: 0.0 for p in parts}
    wet_frac = {p: 0.0 for p in parts}
    for p in parts:
        cap = (
            None
            if external_evaporation_cap_g_s_by_part is None
            else external_evaporation_cap_g_s_by_part.get(p)
        )
        pot, fw, _ = skin_evaporation_potential_g_s(
            reservoir_g=m[p],
            noncontact_area_m2=noncontact_area_m2.get(p, 0.0),
            air_gap_m=air_gap_m.get(p, 0.0),
            t_skin_c=_part_value(t_skin_c, p),
            t_air_c=_part_value(t_air_c, p),
            rh_pct=_part_value(rh_pct, p),
            air_speed_m_s=_part_value(air_speed_m_s, p),
            params=params,
            external_evaporation_cap_g_s=cap,
        )
        evap_pot[p] = pot
        wet_frac[p] = fw
        e = min(m[p], pot * float(dt_s))
        m[p] -= e
        evap_step[p] = e

    release_fraction = 1.0 - math.exp(
        -float(dt_s) / max(float(params.drainage_tau_s), params.epsilon)
    )
    release = {p: 0.0 for p in parts}
    for p in parts:
        m_hold = max(
            float(params.skin_holding_capacity_g_m2)
            * max(float(noncontact_area_m2.get(p, 0.0)), 0.0),
            0.0,
        )
        excess = max(m[p] - m_hold, 0.0)
        r = min(m[p], excess * release_fraction)
        m[p] -= r
        release[p] = r

    incoming = {p: 0.0 for p in parts}
    skin_to_skin = {p: 0.0 for p in parts}
    routed_to_exposed = {p: 0.0 for p in parts}
    routed_to_cf = {p: 0.0 for p in parts}
    external = {p: 0.0 for p in parts}
    downstream_cf = {} if downstream_contact_fraction is None else downstream_contact_fraction
    coverage_map = (
        {p: 1.0 for p in parts}
        if clothing_coverage_fraction is None
        else {
            p: min(max(float(v), 0.0), 1.0)
            for p, v in clothing_coverage_fraction.items()
        }
    )
    eta_recontact = min(max(float(params.recontact_efficiency), 0.0), 1.0)
    available = set(coverage_map.keys()) or set(parts)

    for p in parts:
        r = release[p]
        if r <= 0.0:
            continue
        nbrs = gravity_weighted_downstream_edges(
            origin=p,
            graph=downward_graph,
            available_nodes=available,
            params=params,
            coords=DEFAULT_BODY_PART_COORDS,
        )
        if not nbrs:
            external[p] = r
        else:
            for q, w in nbrs.items():
                x = r * w
                dst_cov = min(max(float(coverage_map.get(q, 1.0)), 0.0), 1.0)
                to_exposed = x * (1.0 - dst_cov)
                to_covered = x * dst_cov

                if to_exposed > params.epsilon:
                    routed_to_exposed[q] = routed_to_exposed.get(q, 0.0) + to_exposed
                    skin_to_skin[p] += to_exposed

                if to_covered > params.epsilon:
                    if q in incoming:
                        f_hyd = min(
                            max(float(downstream_cf.get(q, 0.0)), 0.0),
                            1.0,
                        )
                        to_cf = to_covered * f_hyd * eta_recontact
                        to_ss = to_covered - to_cf
                        routed_to_cf[q] += to_cf
                        incoming[q] += to_ss
                        skin_to_skin[p] += to_ss
                    else:
                        external[p] += to_covered

    for p in parts:
        m[p] += incoming[p]

    residual = (
        sum(m0.values())
        + sum(source_step.values())
        - sum(evap_step.values())
        - sum(routed_to_exposed.values())
        - sum(routed_to_cf.values())
        - sum(external.values())
        - sum(m.values())
    )
    return SkinSideStepResult(
        reservoir_g=m,
        evaporation_step_g=evap_step,
        drainage_release_step_g=release,
        skin_to_skin_step_g=skin_to_skin,
        routed_to_exposed_skin_step_g=routed_to_exposed,
        routed_to_contact_film_step_g=routed_to_cf,
        external_runoff_step_g=external,
        wet_fraction=wet_frac,
        evaporation_potential_g_s=evap_pot,
        mass_balance_residual_g=residual,
    )


def effective_hydraulic_contact_fraction(
    geometric_contact_fraction: float,
    params: ContactFilmParams,
) -> float:
    ca = min(max(float(geometric_contact_fraction), 0.0), 1.0)
    beta = max(float(params.hydraulic_contact_exponent), params.epsilon)
    raw = max(float(params.hydraulic_contact_scale), 0.0) * (ca ** beta)
    raw = (
        max(raw, float(params.min_hydraulic_contact_fraction))
        if ca > 0.0
        else 0.0
    )
    return min(max(raw, 0.0), ca)


def _contact_film_wet_fraction(
    reservoir_g: float,
    area_m2: float,
    params: ContactFilmParams,
) -> float:
    area = max(float(area_m2), 0.0)
    if area <= params.epsilon or reservoir_g <= 0.0:
        return 0.0
    m_hold = max(float(params.film_holding_capacity_g_m2) * area, params.epsilon)
    ratio = max(float(reservoir_g) / m_hold, 0.0)
    gamma = max(float(params.film_wet_area_exponent), params.epsilon)
    return min(max(1.0 - math.exp(-(ratio ** gamma)), 0.0), 1.0)


def _contact_film_evaporation_potential_g_s(
    reservoir_g: float,
    effective_contact_area_m2: float,
    t_skin_c: float,
    t_air_c: float,
    rh_pct: float,
    air_speed_m_s: float,
    skin_params: SkinSideWaterParams,
    params: ContactFilmParams,
    external_evaporation_cap_g_s: float | None = None,
) -> tuple[float, float]:
    area = max(float(effective_contact_area_m2), 0.0)
    fw = _contact_film_wet_fraction(reservoir_g, area, params)
    if area <= params.epsilon or fw <= 0.0:
        return 0.0, fw

    h_m = skin_side_boundary_mass_transfer_coefficient_m_s(
        t_skin_c=t_skin_c,
        t_air_c=t_air_c,
        rh_pct=rh_pct,
        air_speed_m_s=air_speed_m_s,
        lewis_number=skin_params.lewis_number,
        min_air_speed_m_s=skin_params.min_air_speed_m_s,
    )
    d_v = max(float(skin_params.water_vapor_diffusivity_air_m2_s), params.epsilon)
    r_boundary = 1.0 / max(h_m, params.epsilon)
    d_eff_fabric = (
        d_v
        * max(float(skin_params.fabric_porosity), params.epsilon)
        / max(float(skin_params.fabric_tortuosity), params.epsilon)
    )
    r_fabric = max(float(skin_params.fabric_thickness_m), 0.0) / max(
        d_eff_fabric, params.epsilon
    )
    conductance = 1.0 / max(r_boundary + r_fabric, params.epsilon)

    w_skin_sat = skin_side_humidity_ratio_kg_kg(t_skin_c, 100.0)
    w_air = skin_side_humidity_ratio_kg_kg(t_air_c, rh_pct)
    delta_w = max(w_skin_sat - w_air, 0.0)
    rho_da = skin_side_dry_air_density_kg_m3(t_air_c, rh_pct)

    mdot = (
        area
        * fw
        * rho_da
        * delta_w
        * conductance
        * 1000.0
    )
    if external_evaporation_cap_g_s is not None and math.isfinite(
        float(external_evaporation_cap_g_s)
    ):
        mdot = min(mdot, max(float(external_evaporation_cap_g_s), 0.0))
    return max(mdot, 0.0), fw


def fabric_uptake_timescale_s(
    fabric_thickness_m: float,
    effective_capillary_radius_m: float,
    surface_tension_n_m: float,
    contact_angle_rad: float,
    dynamic_viscosity_pa_s: float,
    liquid_tortuosity: float,
    epsilon: float = 1.0e-12,
) -> tuple[float, float]:
    """Lucas-Washburn characteristic liquid uptake time through the textile.

    The effective imbibition coefficient follows the Lucas-Washburn scaling:

        D_uptake = r_eff * sigma * cos(theta) / (2 * mu * tau_liq)

    and the cross-thickness uptake timescale is tau = H^2 / D_uptake.
    The returned tuple is (tau_s, D_uptake_m2_s).
    """

    H = max(float(fabric_thickness_m), epsilon)
    r_eff = max(float(effective_capillary_radius_m), epsilon)
    sigma = max(float(surface_tension_n_m), epsilon)
    mu = max(float(dynamic_viscosity_pa_s), epsilon)
    tau_liq = max(float(liquid_tortuosity), 1.0)
    cos_theta = max(math.cos(float(contact_angle_rad)), 0.0)
    D_uptake = max(r_eff * sigma * cos_theta / (2.0 * mu * tau_liq), epsilon)
    return max((H * H) / D_uptake, epsilon), D_uptake


def liquid_redistribution_diffusivity_m2_s(
    p: WettingPatchParams,
    epsilon: float = 1.0e-12,
) -> float:
    """Return the Lucas-Washburn in-plane liquid-water diffusivity."""
    return fabric_uptake_timescale_s(
        fabric_thickness_m=max(float(p.H), epsilon),
        effective_capillary_radius_m=max(float(p.r_eff), epsilon),
        surface_tension_n_m=max(float(p.sigma), epsilon),
        contact_angle_rad=float(p.theta_c_rad),
        dynamic_viscosity_pa_s=max(float(p.mu), epsilon),
        liquid_tortuosity=max(float(p.liquid_tortuosity), 1.0),
        epsilon=epsilon,
    )[1]


def step_contact_film(
    reservoir_g: Mapping[str, float] | None = None,
    upper_base_sweat_g_s: Mapping[str, float] | None = None,
    geometric_contact_fraction: Mapping[str, float] | None = None,
    upper_role_area_m2: Mapping[str, float] | None = None,
    t_skin_c: float | Mapping[str, float] = 34.0,
    t_air_c: float | Mapping[str, float] = 25.0,
    rh_pct: float | Mapping[str, float] = 50.0,
    air_speed_m_s: float | Mapping[str, float] = 0.2,
    dt_s: float = 60.0,
    skin_params: SkinSideWaterParams | None = None,
    params: ContactFilmParams | None = None,
    fabric_uptake_tau_s_by_part: Mapping[str, float] | None = None,
    external_evaporation_cap_g_s_by_part: Mapping[str, float] | None = None,
) -> ContactFilmStepResult:
    """Advance liquid storage, evaporation and uptake in contact areas."""
    if reservoir_g is None:
        reservoir_g = {}
    if upper_base_sweat_g_s is None:
        upper_base_sweat_g_s = {}
    if geometric_contact_fraction is None:
        geometric_contact_fraction = {}
    if upper_role_area_m2 is None:
        upper_role_area_m2 = {}
    if skin_params is None:
        skin_params = SkinSideWaterParams()
    if params is None:
        params = ContactFilmParams()

    parts = list(reservoir_g.keys())
    m0 = {p: max(float(reservoir_g.get(p, 0.0)), 0.0) for p in parts}
    m = dict(m0)
    eff_ca: Dict[str, float] = {}
    eff_area: Dict[str, float] = {}
    source_step: Dict[str, float] = {}
    base_noncontact_rate: Dict[str, float] = {}

    for p in parts:
        ca = effective_hydraulic_contact_fraction(
            geometric_contact_fraction.get(p, 0.0), params
        )
        area = max(float(upper_role_area_m2.get(p, 0.0)), 0.0)
        base = max(float(upper_base_sweat_g_s.get(p, 0.0)), 0.0)
        eff_ca[p] = ca
        eff_area[p] = area * ca
        source_step[p] = base * ca * float(dt_s)
        base_noncontact_rate[p] = base * (1.0 - ca)
        m[p] += source_step[p]

    evap_pot = {p: 0.0 for p in parts}
    evap_step = {p: 0.0 for p in parts}
    wet_frac = {p: 0.0 for p in parts}
    for p in parts:
        cap = (
            None
            if external_evaporation_cap_g_s_by_part is None
            else external_evaporation_cap_g_s_by_part.get(p)
        )
        pot, fw = _contact_film_evaporation_potential_g_s(
            reservoir_g=m[p],
            effective_contact_area_m2=eff_area[p],
            t_skin_c=_part_value(t_skin_c, p),
            t_air_c=_part_value(t_air_c, p),
            rh_pct=_part_value(rh_pct, p),
            air_speed_m_s=_part_value(air_speed_m_s, p),
            skin_params=skin_params,
            params=params,
            external_evaporation_cap_g_s=cap,
        )
        evap_pot[p] = pot
        wet_frac[p] = fw
        e = min(m[p], pot * float(dt_s))
        m[p] -= e
        evap_step[p] = e

    uptake = {p: 0.0 for p in parts}
    for p in parts:
        tau_uptake = (
            float(fabric_uptake_tau_s_by_part[p])
            if fabric_uptake_tau_s_by_part is not None and p in fabric_uptake_tau_s_by_part
            else fabric_uptake_timescale_s(
                fabric_thickness_m=skin_params.fabric_thickness_m,
                effective_capillary_radius_m=15.0e-6,
                surface_tension_n_m=0.072,
                contact_angle_rad=math.radians(20.0),
                dynamic_viscosity_pa_s=1.0e-3,
                liquid_tortuosity=skin_params.fabric_tortuosity,
                epsilon=params.epsilon,
            )[0]
        )
        uptake_fraction = 1.0 - math.exp(
            -float(dt_s) / max(float(tau_uptake), params.epsilon)
        )
        u = min(m[p], m[p] * uptake_fraction)
        m[p] -= u
        uptake[p] = u

    overflow_release_fraction = 1.0 - math.exp(
        -float(dt_s) / max(float(params.overflow_release_tau_s), params.epsilon)
    )
    overflow_to_skin = {p: 0.0 for p in parts}
    external = {p: 0.0 for p in parts}
    for p in parts:
        hold = max(float(params.film_holding_capacity_g_m2) * eff_area[p], 0.0)
        excess = max(m[p] - hold, 0.0)
        release = min(m[p], excess * overflow_release_fraction)
        m[p] -= release
        f_skin = min(max(float(params.overflow_to_skin_fraction), 0.0), 1.0)
        overflow_to_skin[p] = release * f_skin
        external[p] = release - overflow_to_skin[p]

    residual = (
        sum(m0.values())
        + sum(source_step.values())
        - sum(evap_step.values())
        - sum(uptake.values())
        - sum(overflow_to_skin.values())
        - sum(external.values())
        - sum(m.values())
    )
    return ContactFilmStepResult(
        reservoir_g=m,
        effective_contact_fraction=eff_ca,
        base_noncontact_source_g_s=base_noncontact_rate,
        evaporation_potential_g_s=evap_pot,
        evaporation_step_g=evap_step,
        uptake_to_clothing_step_g=uptake,
        overflow_to_skin_step_g=overflow_to_skin,
        external_runoff_step_g=external,
    )


def _auto_garment_region_role(part: str) -> str:
    if part in DEFAULT_SKIN_SIDE_NODES:
        return "upper"
    if part in {"left_thigh", "right_thigh", "left_leg", "right_leg", "left_foot", "right_foot"}:
        return "lower"
    return "direct"


def interface_contact_fraction_map(
    parts: List[str],
    patches: Mapping[str, WettingPatchParams],
    config: SkinClothingInterfaceConfig,
) -> Dict[str, float]:
    """Compute effective hydraulic contact fraction used for interface routing."""

    roles = config.garment_region_role_by_part or {}
    out: Dict[str, float] = {}
    for p in config.upper_skin_nodes:
        if p not in parts or p not in patches:
            continue
        patch = patches[p]
        role_default = patch.garment_region_role
        role = str(roles.get(p, role_default))
        ca_default = (
            patch.bsa_contact_fraction
            if getattr(patch, "geometric_contact_fraction", None) is None
            else patch.geometric_contact_fraction
        )
        psikuta_geometry = (
            predict_psikuta_part_geometry(
                part=p,
                garment_role=role,
                ease_allowance_cm_by_region=config.psikuta_ease_allowance_cm_by_region,
                garment_girth_cm_by_region=config.psikuta_garment_girth_cm_by_region,
                body_girth_cm_by_region=config.psikuta_body_girth_cm_by_region,
            )
        )
        ca_raw = (
            float(psikuta_geometry[0])
            if psikuta_geometry is not None
            else float((config.geometric_contact_fraction_by_part or {}).get(p, ca_default))
        )
        out[p] = effective_hydraulic_contact_fraction(ca_raw, config.contact_params)
    return out


def advance_skin_clothing_interface_one_step(
    parts: List[str],
    raw_sweat_source_g_s: Mapping[str, float],
    patch_area_m2: Mapping[str, float],
    patches: Mapping[str, WettingPatchParams],
    contact_film_state_g: Mapping[str, float],
    skin_reservoir_state_g: Mapping[str, float],
    t_skin_c: float | Mapping[str, float],
    t_air_c: float | Mapping[str, float],
    rh_pct: float | Mapping[str, float],
    air_speed_m_s: float | Mapping[str, float],
    dt_s: float,
    config: SkinClothingInterfaceConfig,
    exposed_to_skin_side_g_s: Mapping[str, float] | None = None,
    exposed_to_contact_film_g_s: Mapping[str, float] | None = None,
) -> SkinClothingInterfaceStepResult:
    """Advance the skin-clothing boundary and return the clothing source."""
    raw = {p: max(float(raw_sweat_source_g_s.get(p, 0.0)), 0.0) for p in parts}
    roles = config.garment_region_role_by_part or {}

    upper = {p: 0.0 for p in parts}
    lower = {p: 0.0 for p in parts}
    for p in parts:
        role = str(roles.get(p, patches[p].garment_region_role)).lower()
        if role == "auto":
            role = _auto_garment_region_role(p)
        source = raw[p] * min(
            max(float(patches[p].clothing_coverage_fraction), 0.0), 1.0
        )
        if role == "upper":
            upper[p] = source
        elif role == "lower":
            lower[p] = source
        elif role != "none":
            lower[p] = source

    nodes = [p for p in config.upper_skin_nodes if p in parts]
    contact_state = {p: max(float(contact_film_state_g.get(p, 0.0)), 0.0) for p in nodes}
    skin_state = {p: max(float(skin_reservoir_state_g.get(p, 0.0)), 0.0) for p in nodes}
    for p in nodes:
        contact_state[p] += max(float((exposed_to_contact_film_g_s or {}).get(p, 0.0)), 0.0) * float(dt_s)
        skin_state[p] += max(float((exposed_to_skin_side_g_s or {}).get(p, 0.0)), 0.0) * float(dt_s)

    ca_map: Dict[str, float] = {}
    gap_map: Dict[str, float] = {}
    upper_area: Dict[str, float] = {}
    for p in nodes:
        patch = patches[p]
        role_default = patch.garment_region_role
        role = str((config.garment_region_role_by_part or {}).get(p, role_default))
        ca_default = (
            patch.bsa_contact_fraction
            if getattr(patch, "geometric_contact_fraction", None) is None
            else patch.geometric_contact_fraction
        )
        gap_default = (
            patch.L_ag_m
            if getattr(patch, "skin_clothing_air_gap_m", None) is None
            else patch.skin_clothing_air_gap_m
        )
        psikuta_geometry = (
            predict_psikuta_part_geometry(
                part=p,
                garment_role=role,
                ease_allowance_cm_by_region=config.psikuta_ease_allowance_cm_by_region,
                garment_girth_cm_by_region=config.psikuta_garment_girth_cm_by_region,
                body_girth_cm_by_region=config.psikuta_body_girth_cm_by_region,
            )
        )
        if psikuta_geometry is not None:
            ca_raw, gap_raw = psikuta_geometry
        else:
            ca_raw = (config.geometric_contact_fraction_by_part or {}).get(p, ca_default)
            gap_raw = (config.air_gap_m_by_part or {}).get(p, gap_default)
        ca_map[p] = min(max(float(ca_raw), 0.0), 1.0)
        gap_map[p] = max(float(gap_raw), 0.0)
        upper_area[p] = max(float((config.upper_role_area_m2_by_part or {}).get(p, patch_area_m2.get(p, 0.0))), 0.0)

    uptake_tau_map = {
        p: fabric_uptake_timescale_s(
            fabric_thickness_m=patches[p].H,
            effective_capillary_radius_m=patches[p].r_eff,
            surface_tension_n_m=patches[p].sigma,
            contact_angle_rad=patches[p].theta_c_rad,
            dynamic_viscosity_pa_s=patches[p].mu,
            liquid_tortuosity=patches[p].liquid_tortuosity,
            epsilon=config.contact_params.epsilon,
        )[0]
        for p in nodes
    }

    cf = step_contact_film(
        reservoir_g=contact_state,
        upper_base_sweat_g_s={p: upper.get(p, 0.0) for p in nodes},
        geometric_contact_fraction=ca_map,
        upper_role_area_m2=upper_area,
        t_skin_c=t_skin_c,
        t_air_c=t_air_c,
        rh_pct=rh_pct,
        air_speed_m_s=air_speed_m_s,
        dt_s=dt_s,
        skin_params=config.skin_params,
        params=config.contact_params,
        fabric_uptake_tau_s_by_part=uptake_tau_map,
        external_evaporation_cap_g_s_by_part=None,
    )

    skin_source_rate = {
        p: max(float(cf.base_noncontact_source_g_s.get(p, 0.0)), 0.0)
        + max(float(cf.overflow_to_skin_step_g.get(p, 0.0)), 0.0) / max(float(dt_s), 1.0e-12)
        for p in nodes
    }
    noncontact_area = {
        p: max(upper_area.get(p, 0.0) * (1.0 - float(cf.effective_contact_fraction.get(p, 0.0))), 0.0)
        for p in nodes
    }
    lower_pelvis_psikuta = (
        predict_psikuta_part_geometry(
            part="pelvis",
            garment_role="lower",
            ease_allowance_cm_by_region=config.psikuta_ease_allowance_cm_by_region,
            garment_girth_cm_by_region=config.psikuta_garment_girth_cm_by_region,
            body_girth_cm_by_region=config.psikuta_body_girth_cm_by_region,
        )
    )
    lower_pelvis_ca = (
        float(config.lower_pelvis_contact_fraction)
        if config.lower_pelvis_contact_fraction is not None
        else (
            float(lower_pelvis_psikuta[0])
            if lower_pelvis_psikuta is not None
            else float(ca_map.get(config.lower_waist_node, 0.0))
        )
    )
    sr = step_skin_side_network(
        reservoir_g=skin_state,
        noncontact_source_g_s=skin_source_rate,
        noncontact_area_m2=noncontact_area,
        clothing_coverage_fraction={
            p: min(max(float(patches[p].clothing_coverage_fraction), 0.0), 1.0)
            for p in parts
        },
        air_gap_m=gap_map,
        downstream_contact_fraction=cf.effective_contact_fraction,
        downward_graph=config.downward_graph,
        lower_waist_node=config.lower_waist_node,
        lower_waist_ease_cm=config.lower_waist_ease_cm,
        lower_pelvis_contact_fraction=lower_pelvis_ca,
        t_skin_c=t_skin_c,
        t_air_c=t_air_c,
        rh_pct=rh_pct,
        air_speed_m_s=air_speed_m_s,
        dt_s=dt_s,
        params=config.skin_params,
        external_evaporation_cap_g_s_by_part=None,
    )

    contact_film_final_g = dict(cf.reservoir_g)
    for p, amount in sr.routed_to_contact_film_step_g.items():
        if p in contact_film_final_g:
            contact_film_final_g[p] += max(float(amount), 0.0)

    clothing_input = {p: max(float(lower.get(p, 0.0)), 0.0) for p in parts}
    for p in nodes:
        clothing_input[p] += max(float(cf.uptake_to_clothing_step_g.get(p, 0.0)), 0.0) / max(float(dt_s), 1.0e-12)

    initial_total = sum(contact_state.values()) + sum(skin_state.values())
    source_total = sum(upper.get(p, 0.0) * float(dt_s) for p in nodes)
    sink_total = (
        sum(cf.evaporation_step_g.values())
        + sum(cf.uptake_to_clothing_step_g.values())
        + sum(cf.external_runoff_step_g.values())
        + sum(sr.evaporation_step_g.values())
        + sum(sr.routed_to_exposed_skin_step_g.values())
        + sum(sr.external_runoff_step_g.values())
    )
    final_total = sum(contact_film_final_g.values()) + sum(sr.reservoir_g.values())
    combined_residual = initial_total + source_total - sink_total - final_total

    return SkinClothingInterfaceStepResult(
        contact_film_g=contact_film_final_g,
        skin_reservoir_g=dict(sr.reservoir_g),
        clothing_input_g_s=clothing_input,
        contact=cf,
        skin=sr,
        routed_lower_step_g={p: 0.0 for p in parts},
        combined_mass_balance_residual_g=combined_residual,
    )


@dataclass(frozen=True)
class LatentEnergyCouplingConfig:
    """Numerical settings for skin-side latent-heat replacement."""

    relaxation: float = 0.60
    additional_fixed_point_iterations: int = 6
    max_abs_correction_W_per_part: float = 50.0
    convergence_tolerance_W: float = 0.05


@dataclass
class PersonConfig:

    height: float = 1.75
    weight: float = 70.0
    age: int = 30
    sex: str = "male"


@dataclass
class SegmentConfig:
    # ta: air temperature [degC], tr: mean radiant temperature / MRT [degC]
    duration_s: float
    dtime_s: float
    ta: Any
    tr: Any
    rh: Any
    va: Any
    icl: Any
    par: float
    posture: str = "standing"
    solar_W_m2: Any = 0.0


@dataclass
class CouplingConfig:
    person: PersonConfig
    segments: List[SegmentConfig]
    patches: Dict[str, WettingPatchParams]
    patch_neighbor_graph: Dict[str, Dict[str, float]] | None = None
    patch_part_coords: Dict[str, tuple[float, float]] | None = None
    interface: SkinClothingInterfaceConfig = field(default_factory=SkinClothingInterfaceConfig)
    exposed_skin: ExposedSkinWaterConfig = field(default_factory=ExposedSkinWaterConfig)
    latent_energy: LatentEnergyCouplingConfig = field(default_factory=LatentEnergyCouplingConfig)
    # Optional initial JOS3 body-temperature state.
    initial_bodytemp_C: Any | None = None


# ============================================================
# 3) Utility functions
# ============================================================

def equivalent_radius_from_area(area_m2: float) -> float:
    return math.sqrt(area_m2 / math.pi) if area_m2 > 0 else 0.0


def normalize_graph_for_parts(parts: List[str], graph: Dict[str, Dict[str, float]] | None) -> Dict[str, Dict[str, float]]:
    graph = DEFAULT_NEIGHBOR_GRAPH if graph is None else graph
    out: Dict[str, Dict[str, float]] = {}
    for p in parts:
        raw = graph.get(p, {})
        filt = {q: float(w) for q, w in raw.items() if q in parts and float(w) > 0}
        s = sum(filt.values())
        out[p] = ({q: w / s for q, w in filt.items()} if s > 0 else {})
    return out


def resolve_part_coords(parts: List[str], coords: Dict[str, tuple[float, float]] | None) -> Dict[str, tuple[float, float]]:
    base = DEFAULT_BODY_PART_COORDS if coords is None else coords
    missing = [p for p in parts if p not in base]
    if missing:
        raise KeyError(f"Missing coordinates for body parts: {missing}")
    return {p: (float(base[p][0]), float(base[p][1])) for p in parts}


def neighbor_direction_angle(
    src_part: str,
    dst_part: str,
    part_coords: Dict[str, tuple[float, float]],
) -> float | None:
    x0, z0 = part_coords[src_part]
    x1, z1 = part_coords[dst_part]
    dx = x1 - x0
    dz = z1 - z0
    if dx * dx + dz * dz < 1e-12:
        return None
    return math.atan2(dz, dx)


def gravity_preference_factor(
    src_part: str,
    dst_part: str,
    part_coords: Dict[str, tuple[float, float]],
) -> float:
    # Coordinate convention in DEFAULT_BODY_PART_COORDS:
    # larger z = higher on the body, smaller z = lower on the body.
    x0, z0 = part_coords[src_part]
    x1, z1 = part_coords[dst_part]
    dz_down = max(z0 - z1, 0.0)
    distance = math.hypot(x1 - x0, dz_down)
    return dz_down / max(distance, 1.0e-12)


def directional_neighbor_weights(
    src_part: str,
    base_neighbors: Dict[str, float],
    R_sector: np.ndarray,
    r_s: float,
    psi: np.ndarray,
    part_coords: Dict[str, tuple[float, float]],
) -> Dict[str, float]:
    if not base_neighbors:
        return {}

    # directional spill tendency is proportional to how strongly the current
    # front has already extended along each sector direction.
    L = np.maximum(np.asarray(R_sector, dtype=float) - float(r_s), 0.0)

    phi: Dict[str, float] = {}
    for nbr, base_w in base_neighbors.items():
        alpha = neighbor_direction_angle(src_part, nbr, part_coords)
        gfac = gravity_preference_factor(src_part, nbr, part_coords)

        if np.all(L <= 1e-14):
            # Early stage: still apply gravity-priority, even before a strong front emerges.
            phi[nbr] = float(base_w) * gfac
            continue

        if alpha is None:
            # overlapping coordinates (e.g. chest/back): fall back to base weight + gravity preference.
            phi[nbr] = float(base_w) * gfac * float(np.sum(L))
            continue

        align = np.maximum(np.cos(np.asarray(psi, dtype=float) - alpha), 0.0)
        phi[nbr] = float(base_w) * gfac * float(np.sum(L * align))

    total = sum(phi.values())
    if total <= 0:
        return {}
    return {nbr: val / total for nbr, val in phi.items()}


def build_uniform_patches(
    base_params: WettingPatchParams,
    parts: List[str] | None = None,
    overrides: Dict[str, Dict[str, Any]] | None = None,
) -> Dict[str, WettingPatchParams]:
    parts = ALL_BODY_PARTS if parts is None else parts
    overrides = {} if overrides is None else overrides
    base_dict = asdict(base_params)
    patches: Dict[str, WettingPatchParams] = {}
    for part in parts:
        d = copy.deepcopy(base_dict)
        d.update(overrides.get(part, {}))
        patches[part] = WettingPatchParams(**d)
    return patches


def make_default_patch() -> WettingPatchParams:
    """Return the fixed summer-cotton parameter set used in this study."""
    return WettingPatchParams(
        H=0.0006,
        phi_e=0.65,
        DeltaS=0.08,
        k=8.0e-11,
        r_eff=15.0e-6,
        rho=1000.0,
        mu=1.0e-3,
        sigma=0.072,
        theta_c_deg=20.0,
        mdot_e_g_m2_s=0.05,
    )


def clothing_coverage_profile(profile_name: str) -> Dict[str, float]:
    """Return a predefined clothing-coverage map."""
    torso = {"chest": 1.0, "back": 1.0, "pelvis": 1.0}
    short_sleeve = {
        **torso,
        "left_shoulder": 1.0,
        "right_shoulder": 1.0,
        "left_arm": 0.45,
        "right_arm": 0.45,
    }
    long_sleeve = {
        **torso,
        "left_shoulder": 1.0,
        "right_shoulder": 1.0,
        "left_arm": 1.0,
        "right_arm": 1.0,
    }
    shorts = {"pelvis": 1.0, "left_thigh": 1.0, "right_thigh": 1.0}
    long_pants = {
        **shorts,
        "left_leg": 1.0,
        "right_leg": 1.0,
    }
    profiles = {
        "short_sleeve_shorts": {**short_sleeve, **shorts},
        "short_sleeve_long_pants": {**short_sleeve, **long_pants},
        "long_sleeve_long_pants": {**long_sleeve, **long_pants},
    }
    if profile_name not in profiles:
        valid = ", ".join(sorted(profiles))
        raise ValueError(f"Unknown clothing profile '{profile_name}'. Choose from: {valid}")
    coverage = {part: 0.0 for part in ALL_BODY_PARTS}
    coverage.update(profiles[profile_name])
    return coverage


def build_patches_for_coverage(
    base_patch: WettingPatchParams,
    profile_name: str,
) -> Dict[str, WettingPatchParams]:
    """Build body-part patches for a supported clothing configuration."""
    coverage = clothing_coverage_profile(profile_name)
    contact_fraction = {
        "chest": 0.30,
        "back": 0.30,
        "pelvis": 0.30,
        "left_thigh": 0.25,
        "right_thigh": 0.25,
    }
    overrides = {
        part: {
            "clothing_coverage_fraction": coverage[part],
            "bsa_contact_fraction": contact_fraction.get(
                part, base_patch.bsa_contact_fraction
            ),
        }
        for part in ALL_BODY_PARTS
    }
    return build_uniform_patches(base_patch, ALL_BODY_PARTS, overrides)


def get_jos3_key(base_name: str, body_part: str) -> str:
    return f"{base_name}{JOS3_PART_SUFFIX[body_part]}"


def _latest_value(results_dict: dict, key: str) -> float:
    arr = np.asarray(results_dict[key], dtype=float).reshape(-1)
    if len(arr) == 0:
        raise ValueError(f"Key '{key}' exists but contains no data.")
    return float(arr[-1])


def _latest_value_or_default(results_dict: dict, key: str, default: float) -> float:
    if key not in results_dict:
        return float(default)
    arr = np.asarray(results_dict[key], dtype=float).reshape(-1)
    if len(arr) == 0:
        return float(default)
    val = float(arr[-1])
    return val if np.isfinite(val) else float(default)


def _scalar_bsa(results_dict: dict, body_part: str) -> float:
    key = get_jos3_key("BSA", body_part)
    arr = np.asarray(results_dict[key], dtype=float).reshape(-1)
    if len(arr) == 0:
        raise ValueError(f"Key '{key}' exists but contains no data.")
    return float(arr[0])


def expand_part_value(value: Any, parts: List[str]) -> Dict[str, float]:
    if np.isscalar(value):
        return {p: float(value) for p in parts}

    if isinstance(value, dict):
        out = {}
        for p in parts:
            if p not in value:
                raise KeyError(f"Missing dry value for body part '{p}' in dict input.")
            out[p] = float(value[p])
        return out

    arr = np.asarray(value, dtype=float).reshape(-1)
    if len(arr) != len(parts):
        raise ValueError(f"Expected {len(parts)} values, got {len(arr)}.")
    return {p: float(arr[i]) for i, p in enumerate(parts)}


def build_step_schedule(segments: List[SegmentConfig]) -> List[Dict[str, Any]]:
    schedule: List[Dict[str, Any]] = []
    for seg in segments:
        steps = int(round(seg.duration_s / seg.dtime_s))
        if steps <= 0:
            continue
        for _ in range(steps):
            schedule.append(
                {
                    "dt": float(seg.dtime_s),
                    "ta": seg.ta,
                    "tr": seg.tr,
                    "rh": seg.rh,
                    "va": seg.va,
                    "icl": seg.icl,
                    "par": seg.par,
                    "posture": seg.posture,
                    "solar_W_m2": seg.solar_W_m2,
                }
            )
    if not schedule:
        raise ValueError("No simulation steps were scheduled.")
    return schedule


# ============================================================
# 4) Clothing thermal resistance correction
# ============================================================

def mc_t_clo_raw(Mclo_g: float) -> float:
    x = max(0.0, float(Mclo_g))
    return 0.277 + 0.873 / (1.0 + (x / 49.001) ** 1.149)


def mc_t_clo(Mclo_g: float, normalize_to_dry: bool = False) -> float:
    raw = mc_t_clo_raw(Mclo_g)
    if not normalize_to_dry:
        return raw
    return raw / mc_t_clo_raw(0.0)


# ============================================================
# 5) Thermo-psychrometric helper functions
# ============================================================

SIGMA_SB = 5.670374419e-8  # W/m2/K4
R_AIR = 287.055            # J/kg/K
LV_WATER = 2.43e6          # J/kg
SAFE_MIN_TEMP_C = -20.0
SAFE_MAX_TEMP_C = 60.0


def clamp_temperature_C(T_C: float) -> float:
    return float(min(max(T_C, SAFE_MIN_TEMP_C), SAFE_MAX_TEMP_C))


def saturation_vapor_pressure_pa(T_C: float) -> float:
    T_C = min(max(float(T_C), -30.0), 60.0)
    return 610.78 * math.exp(17.27 * T_C / (T_C + 237.3))


def humidity_ratio_from_pv(Pv_Pa: float, P_atm_Pa: float = 101325.0) -> float:
    Pv = min(max(0.0, Pv_Pa), 0.999 * P_atm_Pa)
    return 0.62198 * Pv / max(P_atm_Pa - Pv, 1e-9)


def humidity_ratio_from_T_RH(T_C: float, RH_pct: float, P_atm_Pa: float = 101325.0) -> float:
    Pv = (max(0.0, min(100.0, RH_pct)) / 100.0) * saturation_vapor_pressure_pa(T_C)
    return humidity_ratio_from_pv(Pv, P_atm_Pa=P_atm_Pa)


def moist_air_density(T_C: float, RH_pct: float, P_atm_Pa: float = 101325.0) -> float:
    T_C = clamp_temperature_C(T_C)
    T_K = T_C + 273.15
    Pv = (max(0.0, min(100.0, RH_pct)) / 100.0) * saturation_vapor_pressure_pa(T_C)
    Pd = max(P_atm_Pa - Pv, 1e-9)
    R_v = 461.5
    rho = Pd / (R_AIR * T_K) + Pv / (R_v * T_K)
    return float(rho)


def effective_emissivity(e1: float, e2: float) -> float:
    denom = e1 + e2 - e1 * e2
    if denom <= 0:
        return 0.0
    return (e1 * e2) / denom


def hr_linearized(T1_C: float, T2_C: float, eps_eff: float) -> float:
    Tm_C = clamp_temperature_C(0.5 * (T1_C + T2_C))
    Tm_K = min(max(Tm_C + 273.15, 200.0), 400.0)
    return 4.0 * SIGMA_SB * eps_eff * (Tm_K ** 3)


def h_c_air_boundary_layer(T_surf_C: float, T_air_C: float, Va_m_s: float) -> float:
    h_nat = 2.38 * (abs(T_surf_C - T_air_C) + 1e-6) ** 0.25
    h_for = 8.3 * max(Va_m_s, 0.05) ** 0.6
    return max(h_nat, h_for)


def h_c_air_gap(T_skin_C: float, T_clo_C: float, K_ag_W_m_K: float, L_ag_m: float) -> float:
    h_cond = K_ag_W_m_K / max(L_ag_m, 1e-5)
    h_nat = 1.2 * (abs(T_skin_C - T_clo_C) + 1e-6) ** 0.25
    return max(h_cond, h_nat)


def h_m_from_h_c(h_c: float, c_a_J_kg_K: float, rho_air: float, Le: float) -> float:
    return h_c / max(c_a_J_kg_K * rho_air * (Le ** (2.0 / 3.0)), 1e-12)


def h_m_clothing_air_boundary_layer(
    T_surf_C: float,
    T_air_C: float,
    Va_m_s: float,
    c_a_J_kg_K: float,
    rho_air: float,
    Le: float,
) -> float:
    """Clothing-side vapor conductance under natural or forced convection."""
    h_nat = 2.38 * (abs(T_surf_C - T_air_C) + 1e-6) ** 0.25
    h_for = 8.3 * max(Va_m_s, 0.05) ** 0.6
    return h_m_from_h_c(max(h_nat, h_for), c_a_J_kg_K, rho_air, Le)


def fabric_internal_mass_transfer_coeff(
    D_v_m2_s: float,
    porosity: float,
    tortuosity: float,
    thickness_m: float,
) -> float:
    """
    Effective vapor-transfer coefficient through a porous textile layer [m/s].

    D_eff = D_v * porosity / tortuosity
    h_m,clo = D_eff / thickness

    This adds a fabric-side resistance in series with the external air boundary layer.
    """
    D_eff = max(D_v_m2_s, 0.0) * max(porosity, 1e-6) / max(tortuosity, 1e-6)
    return D_eff / max(thickness_m, 1e-6)


def series_mass_transfer_coeff(h_external_m_s: float, h_internal_m_s: float) -> float:
    """
    Combined mass-transfer coefficient for two resistances in series.
    """
    h_external_m_s = max(h_external_m_s, 1e-12)
    h_internal_m_s = max(h_internal_m_s, 1e-12)
    return 1.0 / (1.0 / h_external_m_s + 1.0 / h_internal_m_s)


def mmc_areal_g_m2_for_patch(p: WettingPatchParams) -> float:
    """
    Physical maximum retained water capacity per garment area [g/m2].

    This is an input material/garment property, expressed as:
        dry garment areal mass * water-to-dry-mass retention ratio.
    """
    return max(float(p.dry_mass_areal_g_m2) * float(p.mmc_ratio_to_dry_mass), 0.0)


def mmc_local_g_for_patch(p: WettingPatchParams, patch_area_m2: float) -> float:
    return mmc_areal_g_m2_for_patch(p) * max(float(patch_area_m2), 0.0)


def dry_mass_local_g_for_patch(p: WettingPatchParams, patch_area_m2: float) -> float:
    return max(float(p.dry_mass_areal_g_m2), 0.0) * max(float(patch_area_m2), 0.0)


def gab_moisture_ratio_kgkg(aw: float, Xm: float, C: float, K: float) -> float:
    """
    GAB-type equilibrium moisture ratio [kg water / kg dry textile].

    aw is water activity, approximated here by the local textile internal RH fraction.
    The coefficients are material inputs and should be calibrated for the actual cotton fabric.
    """
    aw = min(max(float(aw), 0.0), 0.995)
    Xm = max(float(Xm), 0.0)
    C = max(float(C), 1e-12)
    K = min(max(float(K), 1e-12), 0.999999)
    denom = (1.0 - K * aw) * (1.0 - K * aw + C * K * aw)
    if denom <= 1e-12:
        return 0.0
    return max((Xm * C * K * aw) / denom, 0.0)


def bound_water_equilibrium_g_for_patch(
    p: WettingPatchParams,
    patch_area_m2: float,
    water_activity: float,
) -> tuple[float, float]:
    """
    Equilibrium fiber-bound water [g] and equilibrium moisture ratio [kg/kg dry textile].

    The GAB prediction is capped by bound_water_mr_max_kgkg so the bound-water
    state remains fiber sorption, not a second liquid reservoir.
    """
    aw = min(max(float(water_activity), p.bound_water_aw_min), p.bound_water_aw_max)
    mr_raw = gab_moisture_ratio_kgkg(
        aw,
        p.bound_water_Xm_kgkg,
        p.bound_water_C,
        p.bound_water_K,
    )
    mr_eq = min(max(mr_raw, 0.0), max(float(p.bound_water_mr_max_kgkg), 0.0))
    return dry_mass_local_g_for_patch(p, patch_area_m2) * mr_eq, mr_eq


def saturated_water_vapor_density_g_m3(T_C: float) -> float:
    """
    Saturated water-vapor density [g/m3] from ideal gas relation.
    """
    T_K = clamp_temperature_C(T_C) + 273.15
    Pv_sat = saturation_vapor_pressure_pa(T_C)
    rho_v_kg_m3 = Pv_sat / max(461.5 * T_K, 1e-12)
    return 1000.0 * max(rho_v_kg_m3, 0.0)


def pore_vapor_capacity_g_for_patch(
    p: WettingPatchParams,
    T_C: float,
    A_vapor_capacity_equiv_m2: float,
) -> float:
    """
    Physical pore-vapor capacity [g].

    Mvap is water vapor inside textile pore air volume; it should be orders of
    magnitude smaller than liquid and bound water.
    """
    return (
        saturated_water_vapor_density_g_m3(T_C)
        * max(p.H, 0.0)
        * max(p.phi_e, 0.0)
        * max(A_vapor_capacity_equiv_m2, 0.0)
    )


def visible_full_wet_capacity_areal_g_m2_for_patch(p: WettingPatchParams) -> float:
    """Areal water mass needed for the visible front to cover the patch."""
    frac = min(max(float(p.surface_full_wet_mmc_fraction), 1e-6), 1.0)
    return max(frac * mmc_areal_g_m2_for_patch(p), 1e-12)


def apply_mmc_dripping_limit(
    Mliq_g: float,
    Mvap_g: float,
    MMC_local_g: float,
    Mbound_g: float = 0.0,
) -> tuple[float, float, float]:
    """Remove clothing water above MMC, preferentially from mobile liquid."""
    Mliq_g = max(float(Mliq_g), 0.0)
    Mvap_g = max(float(Mvap_g), 0.0)
    if MMC_local_g <= 0:
        return Mliq_g, Mvap_g, 0.0

    total = Mliq_g + Mvap_g + max(float(Mbound_g), 0.0)
    drip_g = max(total - MMC_local_g, 0.0)
    if drip_g <= 0:
        return Mliq_g, Mvap_g, 0.0

    overflow = drip_g
    remove_liq = min(Mliq_g, overflow)
    Mliq_g -= remove_liq
    overflow -= remove_liq

    if overflow > 0:
        remove_vap = min(Mvap_g, overflow)
        Mvap_g -= remove_vap

    return Mliq_g, Mvap_g, drip_g


def excess_over_mmc_g(Mliq_g: float, Mvap_g: float, MMC_local_g: float, Mbound_g: float = 0.0) -> float:
    """Instantaneous total clothing water mass above the selected MMC capacity [g]."""
    if MMC_local_g <= 0:
        return 0.0
    return max(float(Mliq_g) + float(Mvap_g) + float(Mbound_g) - float(MMC_local_g), 0.0)


# ============================================================
# 6) Spillover distribution
# ============================================================

def distribute_inflow_with_spillover(
    own_inflow_g_s: Dict[str, float],
    coverage_ratio: Dict[str, float],
    Mliq_g: Dict[str, float],
    patch_area_m2: Dict[str, float],
    patches: Dict[str, WettingPatchParams],
    neighbor_graph: Dict[str, Dict[str, float]],
    R_state: Dict[str, np.ndarray],
    r_s_map: Dict[str, float],
    psi_grid: Dict[str, np.ndarray],
    part_coords: Dict[str, tuple[float, float]],
    dt_s: float,
    max_iter: int = 25,
    tol: float = 1e-12,
) -> Dict[str, float]:
    """
    Capacity-limited inflow spillover.

    This handles only newly supplied liquid water before it is retained in a
    patch.  A patch keeps as much of the current-step inflow as its remaining
    Mliq capacity allows; only the excess is routed to downstream garment
    patches.  Stored-liquid rebalancing is handled separately by the
    Lucas-Washburn-based in-plane redistribution step.

    Only garment-covered regions are included in the clothing spillover network.
    At garment boundaries, water that would otherwise spill into an uncovered body
    part leaves the retained clothing-water domain rather than creating storage
    in a non-existent cloth patch.
    """
    del coverage_ratio
    all_parts = list(own_inflow_g_s.keys())
    dt = max(float(dt_s), 0.0)
    covered_parts = [
        p for p in all_parts
        if patch_area_m2.get(p, 0.0) > 1e-12 and patches[p].clothing_coverage_fraction > 0.0
    ]

    out = {p: 0.0 for p in all_parts}
    if not covered_parts:
        return out

    parts = covered_parts
    idx = {p: i for i, p in enumerate(parts)}

    pending = np.array([max(0.0, float(own_inflow_g_s[p])) * dt for p in parts], dtype=float)
    retained = np.zeros_like(pending)
    room = np.zeros_like(pending)
    for p_name in parts:
        i = idx[p_name]
        p = patches[p_name]
        liq_cap_areal_g_m2 = max(
            1000.0 * p.rho * p.H * p.phi_e * p.liquid_holding_saturation * p.liquid_capacity_multiplier,
            1e-9,
        )
        Mliq_cap_g = max(liq_cap_areal_g_m2 * patch_area_m2[p_name], 1e-9)
        room[i] = max(Mliq_cap_g - max(float(Mliq_g.get(p_name, 0.0)), 0.0), 0.0)

    directional_graph: Dict[str, Dict[str, float]] = {}
    for p in parts:
        graph_i = directional_neighbor_weights(
            src_part=p,
            base_neighbors=neighbor_graph.get(p, {}),
            R_sector=R_state[p],
            r_s=r_s_map[p],
            psi=psi_grid[p],
            part_coords=part_coords,
        )
        graph_i = {q: w for q, w in graph_i.items() if q in idx and patch_area_m2.get(q, 0.0) > 1e-12}
        wsum = sum(graph_i.values())
        directional_graph[p] = {q: w / wsum for q, w in graph_i.items()} if wsum > 1e-12 else {}

    for _ in range(max_iter):
        keep = np.minimum(pending, room)
        retained += keep
        room = np.maximum(room - keep, 0.0)
        spill = pending - keep

        if np.all(spill < tol):
            pending = np.zeros_like(pending)
            break

        new_pending = np.zeros_like(pending)
        for i, p in enumerate(parts):
            if spill[i] < tol:
                continue

            nbrs = directional_graph.get(p, {})
            if not nbrs:
                # No gravity-admissible downstream garment patch: spilled inflow
                # leaves the retained clothing-water domain as boundary runoff.
                continue

            for q, w in nbrs.items():
                new_pending[idx[q]] += spill[i] * w

        pending = new_pending

    for p in parts:
        out[p] = float(retained[idx[p]] / max(dt, 1.0e-12))
    return out


# ============================================================
# 7) JOS3-led bidirectional coupling helpers
# ============================================================

def clamp_relative_humidity_pct(rh: float) -> float:
    return float(min(max(rh, 0.0), 100.0))


def physical_skin_wettedness_for_coupling(
    raw_wet: float,
    e_sweat_W: float,
    t_skin_C: float,
    ta_C: float,
    rh_pct: float,
) -> float:
    """
    Convert JOS3 Wet output to a physically admissible skin wettedness [0, 1].

    In very hot/humid air, JOS3 can return negative Wet when evaporative capacity
    becomes zero or negative. That is not a physical skin wettedness. For the
    clothing-coupling interface and public outputs, use a bounded value. If sweating
    is active and ambient vapor pressure is near/above skin saturation, interpret
    the interface as fully wet.
    """
    if not np.isfinite(raw_wet):
        return np.nan

    raw_wet = float(raw_wet)
    if 0.0 <= raw_wet <= 1.0:
        return raw_wet

    if raw_wet < 0.0:
        try:
            pv_air = clamp_relative_humidity_pct(rh_pct) / 100.0 * saturation_vapor_pressure_pa(ta_C)
            pv_skin_sat = saturation_vapor_pressure_pa(t_skin_C)
            near_or_above_skin_saturation = pv_air >= 0.85 * pv_skin_sat
        except Exception:
            near_or_above_skin_saturation = False

        if float(e_sweat_W) > 1e-6 and near_or_above_skin_saturation:
            return 1.0

    return float(min(max(raw_wet, 0.0), 1.0))


def apply_jos3_boundary_conditions(
    model,
    parts: List[str],
    ta_map: Dict[str, float],
    tr_map: Dict[str, float],
    rh_map: Dict[str, float],
    va_map: Dict[str, float],
    icl_map: Dict[str, float],
    par_value: float,
):
    ta_vals = [float(ta_map[p]) for p in parts]
    tr_vals = [float(tr_map[p]) for p in parts]
    rh_vals = [float(rh_map[p]) for p in parts]
    va_vals = [float(va_map[p]) for p in parts]
    icl_vals = [float(icl_map[p]) for p in parts]

    model.Ta = ta_vals
    model.Tr = tr_vals
    model.RH = rh_vals
    model.Va = va_vals
    model.Icl = icl_vals
    model.PAR = float(par_value)


def build_jos3_feedback_inputs(
    parts: List[str],
    step: Dict[str, Any],
    patches: Dict[str, WettingPatchParams],
    patch_area_m2: Dict[str, float],
    Aw_guess: Dict[str, float],
    Tclo_guess_C: Dict[str, float],
    Mliq_guess_g: Dict[str, float],
    Mclo_guess_g: Dict[str, float],
    total_patch_area_m2: float,
):
    ta_base_map = expand_part_value(step["ta"], parts)
    tr_input_map = expand_part_value(step["tr"], parts)
    rh_base_map = expand_part_value(step["rh"], parts)
    va_base_map = expand_part_value(step["va"], parts)
    icl_dry_map = expand_part_value(step["icl"], parts)

    # Always use the current segment's radiant boundary.
    tr_base_map = {p: float(tr_input_map[p]) for p in parts}

    icl_wet_map: Dict[str, float] = {}
    MC_t_map: Dict[str, float] = {}
    Mclo_eq_map: Dict[str, float] = {}
    Mclo_eq_for_MCt_map: Dict[str, float] = {}
    MMC_eq_for_MCt_map: Dict[str, float] = {}
    ta_eff_map: Dict[str, float] = {}
    tr_eff_map: Dict[str, float] = {}
    rh_eff_map: Dict[str, float] = {}

    for part in parts:
        p = patches[part]
        raw_patch_area = float(patch_area_m2.get(part, 0.0))
        patch_area = max(raw_patch_area, 1e-12)

        if raw_patch_area <= 1e-12 or p.clothing_coverage_fraction <= 0.0:
            wet_frac = 0.0
            Mclo_eq_map[part] = 0.0
            MMC_eq_for_MCt_map[part] = 0.0
            Mclo_eq_for_MCt_map[part] = 0.0
            MC_t_map[part] = 1.0
            icl_wet_map[part] = 0.0
        else:
            wet_frac = min(max(Aw_guess.get(part, 0.0) / patch_area, 0.0), 1.0)

            if total_patch_area_m2 > 0.0:
                Mclo_eq_map[part] = max(Mclo_guess_g.get(part, 0.0), 0.0) * total_patch_area_m2 / patch_area
                MMC_eq_for_MCt_map[part] = mmc_local_g_for_patch(p, patch_area) * total_patch_area_m2 / patch_area
            else:
                Mclo_eq_map[part] = 0.0
                MMC_eq_for_MCt_map[part] = 0.0

            # Use local areal-equivalent Mclo, but cap the value entering the empirical
            # wet-thermal-resistance correction at the local equivalent MMC.
            Mclo_eq_for_MCt_map[part] = min(
                Mclo_eq_map[part],
                MMC_eq_for_MCt_map[part] if MMC_eq_for_MCt_map[part] > 0 else Mclo_eq_map[part],
            )

            MC_t_map[part] = mc_t_clo(Mclo_eq_for_MCt_map[part], normalize_to_dry=False)
            icl_wet_map[part] = (
                MC_t_map[part] * icl_dry_map[part]
                if MC_t_map[part] < 1.0
                else icl_dry_map[part]
            )

        cap_areal_g_m2 = max(
            1000.0 * p.rho * p.H * p.phi_e * p.liquid_holding_saturation * p.liquid_capacity_multiplier,
            1e-9,
        )
        mliq_fill = min(max(Mliq_guess_g.get(part, 0.0) / (cap_areal_g_m2 * max(Aw_guess.get(part, 0.0), patch_area * 1e-6)), 0.0), 1.0)

        base_ta = float(ta_base_map[part])
        base_tr = float(tr_base_map[part])
        base_rh = float(rh_base_map[part])

        if raw_patch_area <= 1e-12 or p.clothing_coverage_fraction <= 0.0:
            ta_eff_map[part] = base_ta
            tr_eff_map[part] = base_tr
            rh_eff_map[part] = base_rh
        else:
            Tclo_for_feedback = Tclo_guess_C.get(part, base_ta)
            if not np.isfinite(Tclo_for_feedback):
                Tclo_for_feedback = base_ta

            ta_eff = clamp_temperature_C(base_ta + p.jos3_ta_feedback_gain * (Tclo_for_feedback - base_ta))
            tr_eff = clamp_temperature_C(base_tr + p.jos3_tr_feedback_gain * (Tclo_for_feedback - base_tr))

            ta_eff_map[part] = ta_eff
            tr_eff_map[part] = tr_eff

            # Humidity feedback must be done in vapor-pressure space, not by directly
            # adding relative humidity. RH is temperature-dependent, so direct addition
            # can create nonphysical vapor-pressure boundaries in very hot/humid cases.
            pv_air_Pa = clamp_relative_humidity_pct(base_rh) / 100.0 * saturation_vapor_pressure_pa(base_ta)
            pv_wet_cloth_Pa = saturation_vapor_pressure_pa(Tclo_for_feedback)

            # Default jos3_rh_feedback_gain=25 corresponds to beta = wet_frac*mliq_fill.
            # Smaller/larger values scale the mixing strength but beta remains bounded.
            beta_vapor = min(max((p.jos3_rh_feedback_gain / 25.0) * wet_frac * mliq_fill, 0.0), 1.0)

            pv_eff_Pa = (1.0 - beta_vapor) * pv_air_Pa + beta_vapor * pv_wet_cloth_Pa

            # Keep the local boundary below supersaturation at Ta_eff. This is a physical
            # condensation limit and also prevents JOS3 from receiving a numerically
            # pathological 100%RH boundary in very hot still air.
            pv_sat_eff_Pa = saturation_vapor_pressure_pa(ta_eff)
            pv_eff_Pa = min(max(pv_eff_Pa, 0.0), 0.985 * pv_sat_eff_Pa)

            rh_eff_map[part] = clamp_relative_humidity_pct(100.0 * pv_eff_Pa / max(pv_sat_eff_Pa, 1e-12))

    return {
        "ta_base_map": ta_base_map,
        "tr_base_map": tr_base_map,
        "rh_base_map": rh_base_map,
        "va_base_map": va_base_map,
        "icl_dry_map": icl_dry_map,
        "icl_wet_map": icl_wet_map,
        "MC_t_map": MC_t_map,
        "Mclo_eq_map": Mclo_eq_map,
        "Mclo_eq_for_MCt_map": Mclo_eq_for_MCt_map,
        "MMC_eq_for_MCt_map": MMC_eq_for_MCt_map,
        "ta_eff_map": ta_eff_map,
        "tr_eff_map": tr_eff_map,
        "rh_eff_map": rh_eff_map,
    }


def evolve_clothing_one_step(
    parts: List[str],
    step: Dict[str, Any],
    results: dict,
    patches: Dict[str, WettingPatchParams],
    neighbor_graph: Dict[str, Dict[str, float]],
    part_coords: Dict[str, tuple[float, float]],
    local_bsa_m2: Dict[str, float],
    patch_area_m2: Dict[str, float],
    contact_area_m2: Dict[str, float],
    r_s_m: Dict[str, float],
    psi_grid: Dict[str, np.ndarray],
    dpsi_map: Dict[str, float],
    total_patch_area_m2: float,
    state_start: Dict[str, Any],
    prescribed_clothing_input_g_s: Dict[str, float],
):
    dt = float(step["dt"])
    ta_map = expand_part_value(step["ta"], parts)
    tr_map = expand_part_value(step["tr"], parts)
    rh_map = expand_part_value(step["rh"], parts)
    va_map = expand_part_value(step["va"], parts)
    solar_map = expand_part_value(step.get("solar_W_m2", 0.0), parts)

    R_state = {p: np.array(state_start["R_state"][p], dtype=float).copy() for p in parts}
    active = {p: bool(state_start["active"][p]) for p in parts}
    Aw_prev = {p: float(state_start["Aw_prev"][p]) for p in parts}
    Tclo_C = {p: float(state_start["Tclo_C"][p]) for p in parts}
    Mliq_g = {p: float(state_start["Mliq_g"][p]) for p in parts}
    Mvap_g = {p: float(state_start["Mvap_g"][p]) for p in parts}
    Mbound_g = {p: float(state_start.get("Mbound_g", {}).get(p, 0.0)) for p in parts}
    Mclo_g = {p: float(state_start["Mclo_g"][p]) for p in parts}

    t_skin = {part: _latest_value(results, get_jos3_key("Tsk", part)) for part in parts}
    t_core = {part: _latest_value(results, get_jos3_key("Tcr", part)) for part in parts}
    wet_raw = {part: _latest_value(results, get_jos3_key("Wet", part)) for part in parts}
    e_sweat_W = {part: _latest_value(results, get_jos3_key("Esweat", part)) for part in parts}
    wet = {
        part: physical_skin_wettedness_for_coupling(
            raw_wet=wet_raw[part],
            e_sweat_W=e_sweat_W[part],
            t_skin_C=t_skin[part],
            ta_C=float(ta_map[part]),
            rh_pct=float(rh_map[part]),
        )
        for part in parts
    }
    t_mrt = {part: _latest_value_or_default(results, get_jos3_key("Tr", part), float(ta_map[part])) for part in parts}

    own_inflow_g_s: Dict[str, float] = {}
    own_inflow_unscaled_g_s: Dict[str, float] = {}
    jos3_segment_sweat_rate_g_s: Dict[str, float] = {}
    clothing_sweat_input_coverage_scale: Dict[str, float] = {}
    for part in parts:
        p = patches[part]
        m_dot_sw_g_s = max(e_sweat_W[part] / 2418.0, 0.0)
        jos3_segment_sweat_rate_g_s[part] = m_dot_sw_g_s

        cov_frac = min(max(float(getattr(p, "clothing_coverage_fraction", 1.0)), 0.0), 1.0)
        if patch_area_m2.get(part, 0.0) <= 1e-12 or cov_frac <= 0.0:
            clothing_sweat_input_coverage_scale[part] = 0.0
            own_inflow_unscaled_g_s[part] = 0.0
            own_inflow_g_s[part] = 0.0
        else:
            prescribed = max(float(prescribed_clothing_input_g_s.get(part, 0.0)), 0.0)
            clothing_sweat_input_coverage_scale[part] = 1.0
            own_inflow_unscaled_g_s[part] = prescribed
            own_inflow_g_s[part] = prescribed

    coverage_ratio = {
        part: (Aw_prev[part] / patch_area_m2[part] if patch_area_m2[part] > 0 else 0.0)
        for part in parts
    }

    # Capacity-limited inflow spillover handles only newly supplied water that
    # cannot be retained by the source patch in the current time step. Stored
    # liquid water is redistributed later by the Lucas-Washburn-based in-plane
    # liquid transport step.
    effective_inflow_g_s = distribute_inflow_with_spillover(
        own_inflow_g_s=own_inflow_g_s,
        coverage_ratio=coverage_ratio,
        Mliq_g=Mliq_g,
        patch_area_m2=patch_area_m2,
        patches=patches,
        neighbor_graph=neighbor_graph,
        R_state=R_state,
        r_s_map=r_s_m,
        psi_grid=psi_grid,
        part_coords=part_coords,
        dt_s=dt,
    )

    part_diag: Dict[str, dict] = {}

    for part in parts:
        p = patches[part]
        r_s = r_s_m[part]
        patch_area = patch_area_m2[part]
        contact_area = contact_area_m2[part]

        Ta_C = float(ta_map[part])
        RH_pct = float(rh_map[part])
        Va_m_s = float(va_map[part])
        solar_W_m2 = max(float(solar_map[part]), 0.0)
        Tmrt_C = float(t_mrt[part])
        rho_air = moist_air_density(Ta_C, RH_pct, P_atm_Pa=p.P_atm_Pa)

        if patch_area <= 1e-12 or p.clothing_coverage_fraction <= 0.0:
            # Uncovered body part: no clothing storage, no wetting-front feedback.
            state_zero_area = max(local_bsa_m2.get(part, 0.0), 1e-12)
            Tclo_C[part] = Ta_C
            Mliq_g[part] = 0.0
            Mvap_g[part] = 0.0
            Mbound_g[part] = 0.0
            Mclo_g[part] = 0.0
            Aw_prev[part] = 0.0
            part_diag[part] = {
                "t_skin_C": t_skin[part],
                "t_core_C": t_core[part],
                "skin_wettedness_raw": wet_raw[part],
                "skin_wettedness_w": wet[part],
                "t_air_C": Ta_C,
                "t_mrt_C": Tmrt_C,
                "solar_W_m2": solar_W_m2,
                "rh_air_pct": RH_pct,
                "v_air_m_s": Va_m_s,
                "jos3_esweat_W": e_sweat_W[part],
                "jos3_sweat_rate_g_s": e_sweat_W[part] / 2418.0,
                "jos3_sweat_rate_g_m2_s": (e_sweat_W[part] / 2418.0) / state_zero_area,
                "jos3_segment_sweat_rate_g_s": e_sweat_W[part] / 2418.0,
                "own_inflow_unscaled_g_s": 0.0,
                "sweat_input_coverage_scale": 0.0,
                "own_inflow_g_s": 0.0,
                "effective_inflow_g_s": 0.0,
                "spill_diverted_inflow_g_s": 0.0,
                "effective_inflow_over_own": np.nan,
                "Msw_g_m2_s": 0.0,
                "A_wet_prev_m2": 0.0,
                "A_dry_prev_m2": 0.0,
                "coverage_ratio_prev": 0.0,
                "Tclo_C": np.nan,
                "h_c_abl_W_m2_K": np.nan,
                "h_c_ag_W_m2_K": np.nan,
                "h_r_env_W_m2_K": np.nan,
                "alpha_clo_solar": p.alpha_clo_solar,
                "Q_solar_W": 0.0,
                "h_m_abl_m_s": np.nan,
                "h_m_ag_m_s": np.nan,
                "h_m_clo_m_s": np.nan,
                "h_m_evap_total_m_s": np.nan,
                "q_lat_demand_W": 0.0,
                "q_lat_limit_W": 0.0,
                "evap_energy_scale": np.nan,
                "liquid_fill_fraction_wet_zone": 0.0,
                "beta_surface_vapor_activity": 0.0,
                "beta_effective_evap_area": 0.0,
                "liquid_surface_activity": 0.0,
                "A_evap_eff_m2": 0.0,
                "w_surface_eff": np.nan,
                "mdot_evap_wet_potential_total_g_s": 0.0,
                "liquid_connectivity_crit": p.liquid_connectivity_crit,
                "surface_vapor_activity_exponent": p.surface_vapor_activity_exponent,
                "effective_evap_area_exponent": p.effective_evap_area_exponent,
                "water_vapor_diffusivity_m2_s": p.water_vapor_diffusivity_m2_s,
                "vapor_tortuosity": p.vapor_tortuosity,
                "w_air": humidity_ratio_from_T_RH(Ta_C, RH_pct, P_atm_Pa=p.P_atm_Pa),
                "w_skin_sat": humidity_ratio_from_T_RH(t_skin[part], 100.0, P_atm_Pa=p.P_atm_Pa),
                "RH_clo_eq_dry": np.nan,
                "w_clo_eq_dry": np.nan,
                "mdot_e_wet_potential_g_m2_s": 0.0,
                "mdot_e_wet_effective_g_m2_s": 0.0,
                "mdot_evap_wet_actual_g_s": 0.0,
                "mdot_sorp_dry_potential_g_s": 0.0,
                "mdot_sorp_dry_actual_g_s": 0.0,
                "mdot_desorp_dry_potential_g_s": 0.0,
                "mdot_desorp_dry_actual_g_s": 0.0,
                "Q_skin_W": 0.0,
                "Q_env_conv_W": 0.0,
                "Q_env_lw_W": 0.0,
                "q_lat_W": 0.0,
                "Mliq_prev_g": 0.0,
                "Mvap_prev_g": 0.0,
                "Mliq_g": 0.0,
                "Mvap_g": 0.0,
                "Mbound_g": 0.0,
                "Mclo_g": 0.0,
                "Mliq_areal_g_m2": np.nan,
                "Mvap_areal_g_m2": np.nan,
                "Mbound_areal_g_m2": np.nan,
                "Mclo_areal_g_m2": np.nan,
                "dry_mass_areal_g_m2": p.dry_mass_areal_g_m2,
                "mmc_ratio_to_dry_mass": p.mmc_ratio_to_dry_mass,
                "DeltaS": p.DeltaS,
                "MMC_areal_g_m2": mmc_areal_g_m2_for_patch(p),
                "MMC_local_g": 0.0,
                "Mclo_over_MMC": np.nan,
                "excess_over_MMC_g": 0.0,
                "drip_loss_step_g": 0.0,
                "drip_loss_g_s": 0.0,
                "drip_loss_mmc_step_g": 0.0,
                "Mvap_cap_g": 0.0,
                "Mvap_eq_target_g": 0.0,
                "vapor_equilibrium_transfer_g_per_substep": 0.0,
                "A_vapor_capacity_equiv_m2": 0.0,
                "capillary_redist_net_g": 0.0,
                "capillary_redist_gross_g": 0.0,
                "Mliq_cap_g": 0.0,
                "liquid_capacity_areal_g_m2": 0.0,
                "front_capacity_areal_g_m2": visible_full_wet_capacity_areal_g_m2_for_patch(p),
                "front_dRdt_supply_mean_m_s": 0.0,
                "front_dRdt_cap_mean_m_s": 0.0,
                "front_dRdt_actual_mean_m_s": 0.0,
                "front_supply_limited_fraction": np.nan,
                "front_capillary_limited_fraction": np.nan,
                "front_zero_growth_fraction": np.nan,
                "Aw_front_model_m2": 0.0,
                "Aw_mass_consistent_m2": 0.0,
                "Aw_required_from_liquid_m2": 0.0,
                "is_active": 0,
                "Aw_i_m2": 0.0,
                "Aw_i_over_local_bsa": 0.0,
                "Aw_i_over_patch_area": np.nan,
            }
            continue

        # Visible wet area evolves independently from the contact/supply area.
        # active[part] means the source is active, but it does NOT imply the visible wet area
        # must instantly jump to the whole contact area.
        A_wet_prev = min(max(Aw_prev[part], 0.0), patch_area)
        A_dry_prev = max(patch_area - A_wet_prev, 0.0)

        Mliq_prev_g = Mliq_g[part]
        Mvap_prev_g = Mvap_g[part]
        Mbound_prev_g = Mbound_g[part]
        Mliq_tmp_g = Mliq_prev_g
        Mvap_tmp_g = Mvap_prev_g
        Mbound_tmp_g = Mbound_prev_g
        Tclo_tmp_C = Tclo_C[part]

        n_sub = max(int(p.tclo_substeps), 1)
        dt_sub = dt / n_sub

        wet_potential_sum = 0.0
        wet_effective_sum = 0.0
        evap_actual_sum = 0.0
        sorp_potential_sum = 0.0
        sorp_actual_sum = 0.0
        desorp_potential_sum = 0.0
        desorp_actual_sum = 0.0
        q_lat_sum = 0.0
        q_skin_sum = 0.0
        q_env_conv_sum = 0.0
        q_env_lw_sum = 0.0
        h_c_abl_sum = 0.0
        h_c_ag_sum = 0.0
        hr_env_sum = 0.0
        h_m_abl_sum = 0.0
        h_m_ag_sum = 0.0
        h_m_clo_sum = 0.0
        h_m_evap_sum = 0.0
        q_lat_demand_sum = 0.0
        q_lat_limit_sum = 0.0
        evap_energy_scale_sum = 0.0
        liquid_fill_fraction_sum = 0.0
        beta_surface_sum = 0.0
        beta_area_sum = 0.0
        liquid_surface_activity_sum = 0.0
        A_evap_eff_sum = 0.0
        w_surface_eff_last = 0.0
        mdot_e_wet_potential_total_sum = 0.0
        drip_loss_sum_g = 0.0
        drip_loss_mmc_sum_g = 0.0
        Mvap_cap_last = 0.0
        Mvap_eq_target_sum = 0.0
        vapor_equilibrium_transfer_sum = 0.0
        Mbound_eq_target_sum = 0.0
        bound_water_transfer_sum = 0.0
        bound_water_aw_sum = 0.0
        bound_water_mr_eq_sum = 0.0
        A_vapor_capacity_equiv_last = 0.0
        w_a_last = 0.0
        w_sk_last = 0.0
        RH_clo_eq_last = 0.0
        w_clo_eq_last = 0.0
        w_sat_clo_last = 0.0
        Mliq_cap_last = 0.0
        liq_cap_areal_last = 0.0
        A_required_from_liq_last = 0.0
        mdot_e_wet_potential_g_m2_s = 0.0
        mdot_e_wet_effective_g_m2_s = 0.0
        mdot_evap_wet_actual_g_s = 0.0
        mdot_sorp_dry_potential_g_s = 0.0
        mdot_sorp_dry_actual_g_s = 0.0
        mdot_desorp_dry_potential_g_s = 0.0
        mdot_desorp_dry_actual_g_s = 0.0

        for _sub in range(n_sub):
            h_c_abl = h_c_air_boundary_layer(Tclo_tmp_C, Ta_C, Va_m_s)
            h_c_ag = h_c_air_gap(t_skin[part], Tclo_tmp_C, p.K_ag_W_m_K, p.L_ag_m)
            h_m_abl = h_m_clothing_air_boundary_layer(
                Tclo_tmp_C,
                Ta_C,
                Va_m_s,
                p.c_a_J_kg_K,
                rho_air,
                p.Le,
            )
            h_m_ag = h_m_from_h_c(h_c_ag, p.c_a_J_kg_K, rho_air, p.Le)

            # Add fabric-side vapor-transfer resistance in series with the external
            # air boundary layer. This prevents wet cotton from behaving as an
            # unrestricted free-water surface, especially under solar heating.
            h_m_clo = fabric_internal_mass_transfer_coeff(
                p.water_vapor_diffusivity_m2_s,
                p.phi_e,
                p.vapor_tortuosity,
                p.H,
            )
            h_m_evap = series_mass_transfer_coeff(h_m_abl, h_m_clo)

            hr_ag = hr_linearized(t_skin[part], Tclo_tmp_C, effective_emissivity(p.eps_skin, p.eps_clo))
            hr_env = hr_linearized(Tclo_tmp_C, Tmrt_C, p.eps_clo)

            H_skin_total = A_wet_prev * p.K_c_wet_W_m2_K + A_dry_prev * (h_c_ag + hr_ag)
            H_env_conv = patch_area * h_c_abl
            H_env_lw = patch_area * hr_env
            Q_solar_W = patch_area * p.alpha_clo_solar * solar_W_m2

            w_a = humidity_ratio_from_T_RH(Ta_C, RH_pct, P_atm_Pa=p.P_atm_Pa)
            w_sk = humidity_ratio_from_T_RH(t_skin[part], 100.0, P_atm_Pa=p.P_atm_Pa)

            # Vapor/sorbed-water capacity exists in both dry and wet textile regions.
            # The wet-region capacity is smaller, but nonzero, because fully wet cloth still
            # contains pore vapor and fiber-bound/sorbed water.
            A_vapor_capacity_equiv_m2 = max(
                A_dry_prev + p.vapor_capacity_wet_fraction * A_wet_prev,
                0.0,
            )
            Mvap_cap_g = max(
                pore_vapor_capacity_g_for_patch(
                    p, Tclo_tmp_C, A_vapor_capacity_equiv_m2
                ),
                0.0,
            )

            if Mvap_cap_g > 1e-12:
                RH_clo_eq = min(max(Mvap_tmp_g / Mvap_cap_g, 0.0), 1.0)
            else:
                RH_clo_eq = 0.0

            w_clo_eq = humidity_ratio_from_T_RH(Tclo_tmp_C, 100.0 * RH_clo_eq, P_atm_Pa=p.P_atm_Pa)
            w_sat_clo = humidity_ratio_from_T_RH(Tclo_tmp_C, 100.0, P_atm_Pa=p.P_atm_Pa)

            # Full-patch liquid holding capacity for storage.
            # This is separate from the capillary-front liquid requirement used below.
            liq_cap_areal_g_m2 = max(
                1000.0 * p.rho * p.H * p.phi_e * p.liquid_holding_saturation * p.liquid_capacity_multiplier,
                1e-9,
            )
            Mliq_cap_g = liq_cap_areal_g_m2 * patch_area
            MMC_local_g = mmc_local_g_for_patch(p, patch_area)

            # Route body sweat primarily into liquid storage, not into vapor storage.
            liquid_inflow_g_s = p.direct_to_liquid_fraction * effective_inflow_g_s[part]

            # CRP/FRP wet-textile evaporation:
            # Visible wet area Aw is NOT the same as saturated evaporation area. Use the
            # liquid inventory required by the wetting-front model to estimate liquid
            # connectivity. If the current wet area is fully supplied, beta=1 and the patch
            # behaves as a constant-rate drying surface. If not, both the effective surface
            # vapor activity and the effective evaporation area are reduced, representing
            # falling-rate drying controlled by internal liquid transport.
            front_capacity_areal_for_evap_g_m2 = max(visible_full_wet_capacity_areal_g_m2_for_patch(p), 1e-12)
            wet_zone_capacity_g = front_capacity_areal_for_evap_g_m2 * max(A_wet_prev, 0.0)
            liquid_inventory_for_surface_g = max(Mliq_tmp_g + liquid_inflow_g_s * dt_sub, 0.0)

            if wet_zone_capacity_g > 1e-12:
                S_liq_w_raw = liquid_inventory_for_surface_g / wet_zone_capacity_g
            else:
                S_liq_w_raw = 0.0

            Scrit = max(p.liquid_connectivity_crit, 1e-9)
            if A_wet_prev > 1e-12:
                beta_base = min(max(S_liq_w_raw / Scrit, 0.0), 1.0)
            else:
                beta_base = 1.0 if A_wet_prev > 1e-12 else 0.0

            surface_exp = max(p.surface_vapor_activity_exponent, 1e-9)
            area_exp = max(p.effective_evap_area_exponent, 1e-9)

            beta_surface = beta_base ** surface_exp
            beta_area = beta_base ** area_exp
            liquid_fill_fraction = min(max(S_liq_w_raw, 0.0), 1.0)
            liquid_surface_activity = beta_surface

            # Effective surface humidity: not saturated unless the wet textile surface is
            # sufficiently supplied by connected liquid water.
            w_surface_eff = w_a + beta_surface * max(w_sat_clo - w_a, 0.0)

            # Effective evaporation area: visible wet area multiplied by surface liquid
            # connectivity. This separates visual wetting from free-water evaporation.
            A_evap_eff_m2 = max(A_wet_prev, 0.0) * beta_area

            mdot_e_wet_potential_total_g_s = (
                1000.0 * h_m_evap * rho_air * A_evap_eff_m2 * max(w_surface_eff - w_a, 0.0)
            )
            mdot_e_wet_potential_g_m2_s = (
                mdot_e_wet_potential_total_g_s / max(A_wet_prev, 1e-12)
                if A_wet_prev > 1e-12
                else 0.0
            )

            mdot_sorp_dry_potential_g_s = A_dry_prev * p.dry_sorption_scale * 1000.0 * h_m_ag * rho_air * max(w_sk - w_clo_eq, 0.0)
            mdot_desorp_dry_potential_g_s = A_dry_prev * p.dry_desorption_scale * 1000.0 * h_m_evap * rho_air * max(w_clo_eq - w_a, 0.0)

            # Mass availability:
            # evaporation cannot exceed stored liquid plus liquid sweat supplied during the substep.
            liquid_available_rate_g_s = max(Mliq_tmp_g / max(dt_sub, 1e-12) + liquid_inflow_g_s, 0.0)
            mdot_evap_wet_actual_g_s = min(
                mdot_e_wet_potential_total_g_s,
                liquid_available_rate_g_s,
            )
            mdot_e_wet_effective_g_m2_s = (
                mdot_evap_wet_actual_g_s / max(A_wet_prev, 1e-12)
                if A_wet_prev > 1e-12
                else 0.0
            )

            # Keep dry-zone vapor storage as a secondary pathway only.
            vapor_space_rate_g_s = max((Mvap_cap_g - Mvap_tmp_g) / max(dt_sub, 1e-12), 0.0)
            mdot_sorp_dry_actual_g_s = min(mdot_sorp_dry_potential_g_s, vapor_space_rate_g_s)
            vapor_available_rate_g_s = (Mvap_tmp_g + mdot_sorp_dry_actual_g_s * dt_sub) / max(dt_sub, 1e-12)
            mdot_desorp_dry_actual_g_s = min(mdot_desorp_dry_potential_g_s, max(vapor_available_rate_g_s, 0.0))

            C_clo_patch = max(
                p.clo_heat_capacity_areal_J_m2_K * patch_area
                + p.cp_liquid_water_J_kg_K * ((Mliq_tmp_g + Mbound_tmp_g) / 1000.0)
                + p.cp_water_vapor_J_kg_K * (Mvap_tmp_g / 1000.0),
                1e-9,
            )

            Q_skin_W = H_skin_total * (t_skin[part] - Tclo_tmp_C)
            Q_env_conv_W = H_env_conv * (Ta_C - Tclo_tmp_C)
            Q_env_lw_W = H_env_lw * (Tmrt_C - Tclo_tmp_C)

            q_lat_demand_W = (mdot_evap_wet_actual_g_s + mdot_desorp_dry_actual_g_s) / 1000.0 * LV_WATER

            # Energy-limited evaporation:
            # the latent heat demand cannot exceed the positive heat supply available
            # to the clothing node during this substep. This prevents solar radiation
            # from causing unrealistically large evaporation purely through a high Tclo.
            q_lat_limit_W = (
                max(Q_skin_W, 0.0)
                + max(Q_env_conv_W, 0.0)
                + max(Q_env_lw_W, 0.0)
                + max(Q_solar_W, 0.0)
            )
            if q_lat_demand_W > q_lat_limit_W > 0.0:
                evap_energy_scale = q_lat_limit_W / q_lat_demand_W
                mdot_evap_wet_actual_g_s *= evap_energy_scale
                mdot_desorp_dry_actual_g_s *= evap_energy_scale
                q_lat_W = q_lat_limit_W
            elif q_lat_limit_W <= 0.0:
                evap_energy_scale = 0.0
                mdot_evap_wet_actual_g_s = 0.0
                mdot_desorp_dry_actual_g_s = 0.0
                q_lat_W = 0.0
            else:
                evap_energy_scale = 1.0
                q_lat_W = q_lat_demand_W

            mdot_e_wet_effective_g_m2_s = (
                mdot_evap_wet_actual_g_s / max(A_wet_prev, 1e-12)
                if A_wet_prev > 1e-12
                else 0.0
            )

            dTclo_dt = (Q_skin_W + Q_env_conv_W + Q_env_lw_W + Q_solar_W - q_lat_W) / C_clo_patch
            dT_step = p.tclo_relaxation * dTclo_dt * dt_sub
            dT_step = min(max(dT_step, -p.max_dTclo_per_substep_C), p.max_dTclo_per_substep_C)
            Tclo_tmp_C = clamp_temperature_C(Tclo_tmp_C + dT_step)

            # Update liquid and vapor stores.
            Mliq_candidate_g = Mliq_tmp_g + (liquid_inflow_g_s - mdot_evap_wet_actual_g_s) * dt_sub
            Mliq_tmp_g = min(max(Mliq_candidate_g, 0.0), Mliq_cap_g)

            Mvap_candidate_g = Mvap_tmp_g + (mdot_sorp_dry_actual_g_s - mdot_desorp_dry_actual_g_s) * dt_sub
            Mvap_tmp_g = min(max(Mvap_candidate_g, 0.0), Mvap_cap_g)

            # If the dry clothing becomes very humid, condense a fraction of vapor storage
            # into liquid storage. This helps the model produce realistic retained liquid water.
            if RH_clo_eq > p.vapor_to_liquid_rh_threshold:
                frac = (RH_clo_eq - p.vapor_to_liquid_rh_threshold) / max(1.0 - p.vapor_to_liquid_rh_threshold, 1e-12)
                mvap_to_mliq_g = p.vapor_to_liquid_relaxation * frac * Mvap_tmp_g
                mvap_to_mliq_g = min(mvap_to_mliq_g, max(Mliq_cap_g - Mliq_tmp_g, 0.0))
                Mvap_tmp_g = max(Mvap_tmp_g - mvap_to_mliq_g, 0.0)
                Mliq_tmp_g = min(Mliq_tmp_g + mvap_to_mliq_g, Mliq_cap_g)

            # Internal vapor/sorbed-water equilibrium:
            # keep a nonzero pore-vapor / sorbed-water store even when the visible area is
            # fully wet. This is an internal phase redistribution, so it conserves Mclo.
            vapor_activity_eq = min(max(max(beta_surface, RH_clo_eq), 0.0), 1.0)
            Mvap_eq_target_g = Mvap_cap_g * vapor_activity_eq
            vapor_equilibrium_transfer_g = 0.0
            delta_vap_g = Mvap_eq_target_g - Mvap_tmp_g
            relax_vap = min(max(p.vapor_equilibrium_relaxation, 0.0), 1.0)
            if delta_vap_g > 0:
                vapor_equilibrium_transfer_g = min(relax_vap * delta_vap_g, Mliq_tmp_g)
                Mliq_tmp_g = max(Mliq_tmp_g - vapor_equilibrium_transfer_g, 0.0)
                Mvap_tmp_g = min(Mvap_tmp_g + vapor_equilibrium_transfer_g, Mvap_cap_g)
            elif delta_vap_g < 0:
                vapor_equilibrium_transfer_g = -min(relax_vap * (-delta_vap_g), Mvap_tmp_g, max(Mliq_cap_g - Mliq_tmp_g, 0.0))
                Mvap_tmp_g = max(Mvap_tmp_g + vapor_equilibrium_transfer_g, 0.0)
                Mliq_tmp_g = min(Mliq_tmp_g - vapor_equilibrium_transfer_g, Mliq_cap_g)

            # Fiber-bound water exchange.
            # Bound water is governed by a sorption isotherm and does not directly
            # evaporate or drive the visible wetting front.
            wet_frac_bound = min(
                max(A_wet_prev / max(patch_area, 1e-12), 0.0), 1.0
            )
            aw_wet_bound = p.bound_water_aw_max
            aw_dry_bound = min(
                max(RH_pct / 100.0, p.bound_water_aw_min),
                p.bound_water_aw_max,
            )
            aw_bound = (
                wet_frac_bound * aw_wet_bound
                + (1.0 - wet_frac_bound) * aw_dry_bound
            )

            Mbound_eq_target_g, bound_mr_eq = bound_water_equilibrium_g_for_patch(
                p,
                patch_area,
                aw_bound,
            )
            bound_transfer_g = 0.0
            if p.bound_water_tau_s > 1e-12:
                relax_bound = min(max(dt_sub / p.bound_water_tau_s, 0.0), 1.0)
                desired_g = relax_bound * (Mbound_eq_target_g - Mbound_tmp_g)

                if desired_g > 0.0:
                    take_vap_g = min(Mvap_tmp_g, desired_g)
                    Mvap_tmp_g -= take_vap_g
                    Mbound_tmp_g += take_vap_g
                    remaining_g = desired_g - take_vap_g
                    if remaining_g > 0.0:
                        take_liq_g = min(Mliq_tmp_g, remaining_g)
                        Mliq_tmp_g -= take_liq_g
                        Mbound_tmp_g += take_liq_g
                        bound_transfer_g = take_vap_g + take_liq_g
                    else:
                        bound_transfer_g = take_vap_g

                elif desired_g < 0.0:
                    release_request_g = min(Mbound_tmp_g, -desired_g)
                    room_vap_g = max(Mvap_cap_g - Mvap_tmp_g, 0.0)
                    room_liq_g = max(Mliq_cap_g - Mliq_tmp_g, 0.0)
                    actual_release_g = min(release_request_g, room_vap_g + room_liq_g)
                    to_vap_g = min(actual_release_g, room_vap_g)
                    to_liq_g = max(actual_release_g - to_vap_g, 0.0)
                    Mbound_tmp_g -= actual_release_g
                    Mvap_tmp_g += to_vap_g
                    Mliq_tmp_g += to_liq_g
                    bound_transfer_g = -actual_release_g

            # Enforce garment MMC after all phase changes in this substep.
            Mliq_tmp_g, Mvap_tmp_g, drip_mmc_g = apply_mmc_dripping_limit(
                Mliq_tmp_g,
                Mvap_tmp_g,
                MMC_local_g,
                Mbound_g=Mbound_tmp_g,
            )
            drip_loss_sum_g += drip_mmc_g
            drip_loss_mmc_sum_g += drip_mmc_g

            Mvap_cap_last = Mvap_cap_g
            A_vapor_capacity_equiv_last = A_vapor_capacity_equiv_m2

            wet_potential_sum += mdot_e_wet_potential_g_m2_s
            wet_effective_sum += mdot_e_wet_effective_g_m2_s
            evap_actual_sum += mdot_evap_wet_actual_g_s
            sorp_potential_sum += mdot_sorp_dry_potential_g_s
            sorp_actual_sum += mdot_sorp_dry_actual_g_s
            desorp_potential_sum += mdot_desorp_dry_potential_g_s
            desorp_actual_sum += mdot_desorp_dry_actual_g_s
            q_lat_sum += q_lat_W
            q_skin_sum += Q_skin_W
            q_env_conv_sum += Q_env_conv_W
            q_env_lw_sum += Q_env_lw_W
            h_c_abl_sum += h_c_abl
            h_c_ag_sum += h_c_ag
            hr_env_sum += hr_env
            h_m_abl_sum += h_m_abl
            h_m_ag_sum += h_m_ag
            h_m_clo_sum += h_m_clo
            h_m_evap_sum += h_m_evap
            q_lat_demand_sum += q_lat_demand_W
            q_lat_limit_sum += q_lat_limit_W if not np.isnan(q_lat_limit_W) else q_lat_demand_W
            evap_energy_scale_sum += evap_energy_scale
            liquid_fill_fraction_sum += liquid_fill_fraction
            beta_surface_sum += beta_surface
            beta_area_sum += beta_area
            liquid_surface_activity_sum += liquid_surface_activity
            A_evap_eff_sum += A_evap_eff_m2
            w_surface_eff_last = w_surface_eff
            mdot_e_wet_potential_total_sum += mdot_e_wet_potential_total_g_s
            Mvap_eq_target_sum += Mvap_eq_target_g
            vapor_equilibrium_transfer_sum += vapor_equilibrium_transfer_g
            Mbound_eq_target_sum += Mbound_eq_target_g
            bound_water_transfer_sum += bound_transfer_g
            bound_water_aw_sum += aw_bound
            bound_water_mr_eq_sum += bound_mr_eq

            w_a_last = w_a
            w_sk_last = w_sk
            RH_clo_eq_last = RH_clo_eq
            w_clo_eq_last = w_clo_eq
            w_sat_clo_last = w_sat_clo
            Mliq_cap_last = Mliq_cap_g
            liq_cap_areal_last = liq_cap_areal_g_m2

        mdot_e_wet_potential_g_m2_s = wet_potential_sum / n_sub
        mdot_e_wet_effective_g_m2_s = wet_effective_sum / n_sub
        mdot_evap_wet_actual_g_s = evap_actual_sum / n_sub
        mdot_sorp_dry_potential_g_s = sorp_potential_sum / n_sub
        mdot_sorp_dry_actual_g_s = sorp_actual_sum / n_sub
        mdot_desorp_dry_potential_g_s = desorp_potential_sum / n_sub
        mdot_desorp_dry_actual_g_s = desorp_actual_sum / n_sub
        mdot_e_wet_effective_kg_m2_s = mdot_e_wet_effective_g_m2_s / 1000.0

        Tclo_C[part] = Tclo_tmp_C
        Mliq_g[part] = Mliq_tmp_g
        Mvap_g[part] = Mvap_tmp_g
        Mbound_g[part] = Mbound_tmp_g
        Mclo_g[part] = Mliq_tmp_g + Mvap_tmp_g + Mbound_tmp_g

        Msw_eff_g_m2_s = effective_inflow_g_s[part] / max(contact_area, 1e-12)

        DeltaS_flow_eff = max(float(p.DeltaS), 1e-12)
        front_dRdt_supply_mean = np.nan
        front_dRdt_cap_mean = np.nan
        front_dRdt_actual_mean = np.nan
        front_supply_limited_fraction = np.nan
        front_capillary_limited_fraction = np.nan
        front_zero_growth_fraction = np.nan

        if active[part]:
            R = R_state[part]
            R_safe = np.maximum(R, r_s + p.eps_R)
            L = R_safe - r_s
            log_term = np.maximum(np.log(R_safe / r_s), 1e-14)

            P_ev = (
                p.n_s * p.mu * mdot_e_wet_effective_kg_m2_s / (4.0 * p.k * p.rho * p.H)
            ) * ((r_s ** 2 - R_safe ** 2) + 2.0 * R_safe ** 2 * log_term)

            dRdt_supply = (
                ((Msw_eff_g_m2_s / 1000.0) / (2.0 * p.rho)) * r_s ** 2
                - (p.n_s * mdot_e_wet_effective_kg_m2_s / (2.0 * p.rho)) * (R_safe ** 2 - r_s ** 2)
            ) / (p.H * p.phi_e * DeltaS_flow_eff * R_safe)

            dRdt_cap = (
                p.k / (p.mu * p.phi_e * DeltaS_flow_eff * R_safe * log_term)
                * (p.P_c + p.rho * p.g_parallel * L * np.cos(psi_grid[part]) - P_ev)
            )

            dRdt = np.maximum(np.minimum(dRdt_supply, dRdt_cap), 0.0)

            finite_mask = np.isfinite(dRdt_supply) & np.isfinite(dRdt_cap)
            if np.any(finite_mask):
                front_dRdt_supply_mean = float(np.nanmean(dRdt_supply[finite_mask]))
                front_dRdt_cap_mean = float(np.nanmean(dRdt_cap[finite_mask]))
                front_dRdt_actual_mean = float(np.nanmean(dRdt[finite_mask]))
                front_supply_limited_fraction = float(np.mean(dRdt_supply[finite_mask] <= dRdt_cap[finite_mask]))
                front_capillary_limited_fraction = float(np.mean(dRdt_cap[finite_mask] < dRdt_supply[finite_mask]))
                front_zero_growth_fraction = float(np.mean(dRdt[finite_mask] <= 1e-12))

            R_new = R_safe + dRdt * dt
            R_state[part] = R_new
            # Visible wet area only counts expansion OUTSIDE the source/contact zone.
            # This prevents the first computed time step from instantly assigning the whole
            # source area as visible wetting.
            Aw_front = min(
                0.5 * np.sum(np.maximum(R_new ** 2 - r_s ** 2, 0.0)) * dpsi_map[part],
                patch_area,
            )
        else:
            Aw_front = 0.0

        # Wetting-front area closure.
        # Aw_i is now determined by the explicit directional front R(psi,t), not by an
        # empirical Mclo/MMC formula and not by a latched "non-receding" area constraint.
        #
        # The contact/source zone is not counted at t=0. It becomes visible only when the
        # currently retained liquid is sufficient to wet that zone. This prevents the
        # earlier artificial 0.99999 plateau while still letting the source zone contribute
        # once water is actually present.
        front_capacity_areal_g_m2 = max(visible_full_wet_capacity_areal_g_m2_for_patch(p), 1e-12)

        # Visible surface wetting is constrained by retained water. Based on the measured/
        # empirical cotton-garment relation used here, Aw/Apatch=1 requires
        # surface_full_wet_mmc_fraction * MMC by default (currently 0.60).
        Mclo_for_visibility_g = (
            Mliq_g[part]
            + Mvap_g[part]
            + max(effective_inflow_g_s[part], 0.0) * dt
        )

        A_visible_from_liquid_m2 = min(max(Mclo_for_visibility_g / front_capacity_areal_g_m2, 0.0), patch_area)
        A_source_visible_m2 = min(contact_area, A_visible_from_liquid_m2)

        A_front_visible_m2 = min(A_source_visible_m2 + Aw_front, patch_area)

        # This is now a physical visibility constraint, not a forcing term:
        # the geometric front may be large, but visible wet area cannot exceed the area
        # supported by retained water according to the measured full-wet capacity.
        A_mass_consistent_m2 = A_visible_from_liquid_m2

        A_wet_new = min(
            max(A_front_visible_m2, 0.0),
            A_mass_consistent_m2,
            patch_area,
        )
        A_required_from_liq = A_mass_consistent_m2

        Aw_prev[part] = A_wet_new
        A_required_from_liq_last = A_required_from_liq

        part_diag[part] = {
            "t_skin_C": t_skin[part],
            "t_core_C": t_core[part],
            "skin_wettedness_raw": wet_raw[part],
            "skin_wettedness_w": wet[part],
            "t_air_C": Ta_C,
            "t_mrt_C": Tmrt_C,
            "solar_W_m2": solar_W_m2,
            "rh_air_pct": RH_pct,
                "v_air_m_s": Va_m_s,
            "jos3_esweat_W": e_sweat_W[part],
            # Clothing-facing sweat rate after skin-interface transport.
            "jos3_sweat_rate_g_s": own_inflow_g_s[part],
            "jos3_sweat_rate_g_m2_s": (
                own_inflow_g_s[part] / max(local_bsa_m2[part], 1e-12)
            ),
            "jos3_segment_sweat_rate_g_s": jos3_segment_sweat_rate_g_s[part],
            "own_inflow_unscaled_g_s": own_inflow_unscaled_g_s[part],
            "sweat_input_coverage_scale": clothing_sweat_input_coverage_scale[part],
            "own_inflow_g_s": own_inflow_g_s[part],
            "effective_inflow_g_s": effective_inflow_g_s[part],
            "spill_diverted_inflow_g_s": max(own_inflow_g_s[part] - effective_inflow_g_s[part], 0.0),
            "effective_inflow_over_own": (
                effective_inflow_g_s[part] / max(own_inflow_g_s[part], 1e-12)
            ),
            "Msw_g_m2_s": Msw_eff_g_m2_s,
            "A_wet_prev_m2": A_wet_prev,
            "A_dry_prev_m2": A_dry_prev,
            "coverage_ratio_prev": coverage_ratio[part],
            "Tclo_C": Tclo_C[part],
            "h_c_abl_W_m2_K": h_c_abl_sum / n_sub,
            "h_c_ag_W_m2_K": h_c_ag_sum / n_sub,
            "h_r_env_W_m2_K": hr_env_sum / n_sub,
            "alpha_clo_solar": p.alpha_clo_solar,
            "Q_solar_W": patch_area * p.alpha_clo_solar * solar_W_m2,
            "h_m_abl_m_s": h_m_abl_sum / n_sub,
            "h_m_ag_m_s": h_m_ag_sum / n_sub,
            "h_m_clo_m_s": h_m_clo_sum / n_sub,
            "h_m_evap_total_m_s": h_m_evap_sum / n_sub,
            "q_lat_demand_W": q_lat_demand_sum / n_sub,
            "q_lat_limit_W": q_lat_limit_sum / n_sub,
            "evap_energy_scale": evap_energy_scale_sum / n_sub,
            "liquid_fill_fraction_wet_zone": liquid_fill_fraction_sum / n_sub,
            "beta_surface_vapor_activity": beta_surface_sum / n_sub,
            "beta_effective_evap_area": beta_area_sum / n_sub,
            "liquid_surface_activity": liquid_surface_activity_sum / n_sub,
            "A_evap_eff_m2": A_evap_eff_sum / n_sub,
            "w_surface_eff": w_surface_eff_last,
            "mdot_evap_wet_potential_total_g_s": mdot_e_wet_potential_total_sum / n_sub,
            "liquid_connectivity_crit": p.liquid_connectivity_crit,
            "surface_vapor_activity_exponent": p.surface_vapor_activity_exponent,
            "effective_evap_area_exponent": p.effective_evap_area_exponent,
            "water_vapor_diffusivity_m2_s": p.water_vapor_diffusivity_m2_s,
            "vapor_tortuosity": p.vapor_tortuosity,
            "w_air": w_a_last,
            "w_skin_sat": w_sk_last,
            "RH_clo_eq_dry": RH_clo_eq_last,
            "w_clo_eq_dry": w_clo_eq_last,
            "mdot_e_wet_potential_g_m2_s": mdot_e_wet_potential_g_m2_s,
            "mdot_e_wet_effective_g_m2_s": mdot_e_wet_effective_g_m2_s,
            "mdot_evap_wet_actual_g_s": mdot_evap_wet_actual_g_s,
            "mdot_sorp_dry_potential_g_s": mdot_sorp_dry_potential_g_s,
            "mdot_sorp_dry_actual_g_s": mdot_sorp_dry_actual_g_s,
            "mdot_desorp_dry_potential_g_s": mdot_desorp_dry_potential_g_s,
            "mdot_desorp_dry_actual_g_s": mdot_desorp_dry_actual_g_s,
            "Q_skin_W": q_skin_sum / n_sub,
            "Q_env_conv_W": q_env_conv_sum / n_sub,
            "Q_env_lw_W": q_env_lw_sum / n_sub,
            "q_lat_W": q_lat_sum / n_sub,
            "Mliq_prev_g": Mliq_prev_g,
            "Mvap_prev_g": Mvap_prev_g,
            "Mbound_prev_g": Mbound_prev_g,
            "Mliq_g": Mliq_g[part],
            "Mvap_g": Mvap_g[part],
            "Mbound_g": Mbound_g[part],
            "Mclo_g": Mclo_g[part],
            "Mliq_areal_g_m2": Mliq_g[part] / max(patch_area, 1e-12),
            "Mvap_areal_g_m2": Mvap_g[part] / max(patch_area, 1e-12),
            "Mbound_areal_g_m2": Mbound_g[part] / max(patch_area, 1e-12),
            "Mclo_areal_g_m2": Mclo_g[part] / max(patch_area, 1e-12),
            "dry_mass_areal_g_m2": p.dry_mass_areal_g_m2,
            "mmc_ratio_to_dry_mass": p.mmc_ratio_to_dry_mass,
            "DeltaS": p.DeltaS,
            "surface_full_wet_mmc_fraction": p.surface_full_wet_mmc_fraction,
            "visible_full_wet_capacity_areal_g_m2": visible_full_wet_capacity_areal_g_m2_for_patch(p),
            "MMC_areal_g_m2": mmc_areal_g_m2_for_patch(p),
            "MMC_local_g": mmc_local_g_for_patch(p, patch_area),
            "Mclo_over_MMC": Mclo_g[part] / max(mmc_local_g_for_patch(p, patch_area), 1e-12),
            "excess_over_MMC_g": excess_over_mmc_g(Mliq_g[part], Mvap_g[part], mmc_local_g_for_patch(p, patch_area), Mbound_g[part]),
            "Mbound_eq_target_g": Mbound_eq_target_sum / n_sub,
            "bound_water_transfer_g_per_substep": bound_water_transfer_sum / n_sub,
            "bound_water_aw": bound_water_aw_sum / n_sub,
            "bound_water_mr_eq_kgkg": bound_water_mr_eq_sum / n_sub,
            "bound_water_Xm_kgkg": p.bound_water_Xm_kgkg,
            "bound_water_C": p.bound_water_C,
            "bound_water_K": p.bound_water_K,
            "bound_water_tau_s": p.bound_water_tau_s,
            "drip_loss_step_g": drip_loss_sum_g,
            "drip_loss_g_s": drip_loss_sum_g / max(dt, 1e-12),
            "drip_loss_mmc_step_g": drip_loss_mmc_sum_g,
            "Mvap_cap_g": Mvap_cap_last,
            "Mvap_eq_target_g": Mvap_eq_target_sum / n_sub,
            "vapor_equilibrium_transfer_g_per_substep": vapor_equilibrium_transfer_sum / n_sub,
            "A_vapor_capacity_equiv_m2": A_vapor_capacity_equiv_last,
            "Mliq_cap_g": Mliq_cap_last,
            "liquid_capacity_areal_g_m2": liq_cap_areal_last,
            "front_capacity_areal_g_m2": front_capacity_areal_g_m2,
            "front_dRdt_supply_mean_m_s": front_dRdt_supply_mean,
            "front_dRdt_cap_mean_m_s": front_dRdt_cap_mean,
            "front_dRdt_actual_mean_m_s": front_dRdt_actual_mean,
            "front_supply_limited_fraction": front_supply_limited_fraction,
            "front_capillary_limited_fraction": front_capillary_limited_fraction,
            "front_zero_growth_fraction": front_zero_growth_fraction,
            "Aw_front_model_m2": A_front_visible_m2,
            "Aw_mass_consistent_m2": A_mass_consistent_m2,
            "Aw_required_from_liquid_m2": A_required_from_liq_last,
            "is_active": int(active[part]),
            "Aw_i_m2": A_wet_new,
            "Aw_i_over_local_bsa": (A_wet_new / local_bsa_m2[part]) if local_bsa_m2[part] > 0 else np.nan,
            "Aw_i_over_patch_area": (A_wet_new / patch_area) if patch_area > 0 else np.nan,
        }

    # Post-step in-garment capillary redistribution of stored liquid.
    # This is mass-conserving and smooths unrealistic local Mliq peaks.
    Mliq_after_redist_g, redist_net_g, redist_gross_g = apply_capillary_liquid_redistribution(
        parts=parts,
        Mliq_g=Mliq_g,
        patches=patches,
        patch_area_m2=patch_area_m2,
        neighbor_graph=neighbor_graph,
        dt=dt,
    )
    for p_name in parts:
        p_local = patches[p_name]
        covered_i = patch_area_m2[p_name] > 1e-12 and p_local.clothing_coverage_fraction > 0.0

        if not covered_i:
            Mliq_g[p_name] = 0.0
            Mvap_g[p_name] = 0.0
            Mbound_g[p_name] = 0.0
            Mclo_g[p_name] = 0.0
            if p_name in part_diag:
                part_diag[p_name]["capillary_redist_net_g"] = 0.0
                part_diag[p_name]["capillary_redist_gross_g"] = 0.0
                part_diag[p_name]["drip_after_redist_g"] = 0.0
                part_diag[p_name]["drip_loss_step_g"] = 0.0
                part_diag[p_name]["drip_loss_g_s"] = 0.0
                part_diag[p_name]["Mliq_g"] = 0.0
                part_diag[p_name]["Mvap_g"] = 0.0
                part_diag[p_name]["Mbound_g"] = 0.0
                part_diag[p_name]["Mclo_g"] = 0.0
                part_diag[p_name]["Mliq_areal_g_m2"] = np.nan
                part_diag[p_name]["Mvap_areal_g_m2"] = np.nan
                part_diag[p_name]["Mbound_areal_g_m2"] = np.nan
                part_diag[p_name]["Mclo_areal_g_m2"] = np.nan
                part_diag[p_name]["Mclo_over_MMC"] = np.nan
                part_diag[p_name]["excess_over_MMC_g"] = 0.0
            continue

        area_i = max(patch_area_m2[p_name], 1e-12)
        MMC_local_i = mmc_local_g_for_patch(p_local, area_i)

        Mliq_i, Mvap_i, drip_redist_g = apply_mmc_dripping_limit(
            Mliq_after_redist_g[p_name],
            Mvap_g[p_name],
            MMC_local_i,
            Mbound_g=Mbound_g[p_name],
        )

        Mliq_g[p_name] = Mliq_i
        Mvap_g[p_name] = Mvap_i
        Mclo_g[p_name] = Mliq_g[p_name] + Mvap_g[p_name] + Mbound_g[p_name]

        if p_name in part_diag:
            total_drip_g = float(part_diag[p_name].get("drip_loss_step_g", 0.0)) + drip_redist_g
            part_diag[p_name]["capillary_redist_net_g"] = redist_net_g[p_name]
            part_diag[p_name]["capillary_redist_gross_g"] = redist_gross_g[p_name]
            part_diag[p_name]["drip_after_redist_g"] = drip_redist_g
            part_diag[p_name]["drip_loss_step_g"] = total_drip_g
            part_diag[p_name]["drip_loss_g_s"] = total_drip_g / max(dt, 1e-12)
            part_diag[p_name]["Mliq_g"] = Mliq_g[p_name]
            part_diag[p_name]["Mvap_g"] = Mvap_g[p_name]
            part_diag[p_name]["Mbound_g"] = Mbound_g[p_name]
            part_diag[p_name]["Mclo_g"] = Mclo_g[p_name]
            part_diag[p_name]["Mliq_areal_g_m2"] = Mliq_g[p_name] / area_i
            part_diag[p_name]["Mvap_areal_g_m2"] = Mvap_g[p_name] / area_i
            part_diag[p_name]["Mbound_areal_g_m2"] = Mbound_g[p_name] / area_i
            part_diag[p_name]["Mclo_areal_g_m2"] = Mclo_g[p_name] / area_i
            part_diag[p_name]["Mclo_over_MMC"] = Mclo_g[p_name] / max(MMC_local_i, 1e-12)
            part_diag[p_name]["excess_over_MMC_g"] = excess_over_mmc_g(Mliq_g[p_name], Mvap_g[p_name], MMC_local_i, Mbound_g[p_name])

    state_end = {
        "R_state": R_state,
        "active": active,
        "Aw_prev": Aw_prev,
        "Tclo_C": Tclo_C,
        "Mliq_g": Mliq_g,
        "Mvap_g": Mvap_g,
        "Mbound_g": Mbound_g,
        "Mclo_g": Mclo_g,
    }
    return state_end, part_diag, t_mrt


def apply_capillary_liquid_redistribution(
    parts: List[str],
    Mliq_g: Dict[str, float],
    patches: Dict[str, WettingPatchParams],
    patch_area_m2: Dict[str, float],
    neighbor_graph: Dict[str, Dict[str, float]],
    dt: float,
) -> tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """
    Redistribute retained liquid water between adjacent garment-covered patches only.

    Uncovered body regions are not part of the clothing network; they cannot store
    clothing water and cannot receive capillary redistribution.
    """
    all_parts = list(parts)
    covered_parts = [
        p for p in all_parts
        if patch_area_m2.get(p, 0.0) > 1e-12 and patches[p].clothing_coverage_fraction > 0.0
    ]

    net = {p: 0.0 for p in all_parts}
    gross = {p: 0.0 for p in all_parts}
    M = {
        p: (max(float(Mliq_g.get(p, 0.0)), 0.0) if p in covered_parts else 0.0)
        for p in all_parts
    }

    if not covered_parts:
        return M, net, gross

    covered_set = set(covered_parts)

    # Build undirected edge list only within garment-covered regions.
    seen = set()
    edges = []
    for p, nbrs in neighbor_graph.items():
        if p not in covered_set:
            continue
        for q, w in nbrs.items():
            if q not in covered_set or float(w) <= 0:
                continue
            key = tuple(sorted((p, q)))
            if key in seen:
                continue
            seen.add(key)
            edges.append((p, q, float(w)))

    max_substeps = max(max(int(patches[p].liquid_redistribution_substeps), 1) for p in covered_parts)
    dt_sub = float(dt) / max_substeps

    for _ in range(max_substeps):
        for p, q, w_edge in edges:
            Ap = max(patch_area_m2[p], 1e-12)
            Aq = max(patch_area_m2[q], 1e-12)
            up = M[p] / Ap
            uq = M[q] / Aq
            du = up - uq
            if abs(du) <= 1e-12:
                continue

            if du > 0:
                src, dst = p, q
                diff = du
            else:
                src, dst = q, p
                diff = -du

            ps = patches[src]
            pd = patches[dst]
            D_liq = min(
                liquid_redistribution_diffusivity_m2_s(ps),
                liquid_redistribution_diffusivity_m2_s(pd),
            )
            if D_liq <= 0:
                continue
            gravity_factor = gravity_preference_factor(src, dst, DEFAULT_BODY_PART_COORDS)
            if gravity_factor <= 0.0:
                continue

            As = max(patch_area_m2[src], 1e-12)
            Ad = max(patch_area_m2[dst], 1e-12)
            interface_width_m = math.sqrt(min(As, Ad))
            transport_length_m = max(0.5 * (math.sqrt(As) + math.sqrt(Ad)), 1e-6)

            proposed_g = D_liq * w_edge * gravity_factor * interface_width_m / transport_length_m * diff * dt_sub

            liq_cap_areal_dst = max(
                1000.0 * pd.rho * pd.H * pd.phi_e * pd.liquid_holding_saturation * pd.liquid_capacity_multiplier,
                1e-9,
            )
            Mliq_cap_dst = liq_cap_areal_dst * Ad
            room_dst = max(Mliq_cap_dst - M[dst], 0.0)

            max_frac = min(
                max(ps.liquid_redistribution_max_fraction_per_substep, 0.0),
                max(pd.liquid_redistribution_max_fraction_per_substep, 0.0),
            )
            transfer_g = min(max(proposed_g, 0.0), M[src] * max_frac, room_dst)

            if transfer_g <= 0:
                continue

            M[src] -= transfer_g
            M[dst] += transfer_g
            net[src] -= transfer_g
            net[dst] += transfer_g
            gross[src] += transfer_g
            gross[dst] += transfer_g

    for p in all_parts:
        if p not in covered_set:
            M[p] = 0.0
            net[p] = 0.0
            gross[p] = 0.0

    return M, net, gross


# ============================================================
# 7) Coupled simulation with JOS3-led bidirectional iteration
# ============================================================

def run_coupled_model(cfg: CouplingConfig):
    """Run the coupled JOS3 and clothing heat-moisture model."""
    parts = list(cfg.patches.keys())
    graph = normalize_graph_for_parts(parts, cfg.patch_neighbor_graph)
    part_coords = resolve_part_coords(parts, cfg.patch_part_coords)
    schedule = build_step_schedule(cfg.segments)

    model = JOS3(
        height=cfg.person.height,
        weight=cfg.person.weight,
        age=cfg.person.age,
        sex=cfg.person.sex,
        ex_output="all",
    )
    if cfg.initial_bodytemp_C is not None:
        injected = np.asarray(cfg.initial_bodytemp_C, dtype=float).copy()
        native_shape = np.asarray(model.bodytemp, dtype=float).shape
        if injected.shape != native_shape or not np.all(np.isfinite(injected)):
            raise ValueError(
                "initial_bodytemp_C must be finite and have the same shape as JOS3 bodytemp. "
                f"Expected {native_shape}, got {injected.shape}."
            )
        model.bodytemp = injected

    time_s: List[float] = [0.0]
    patch_records: Dict[str, List[dict]] = {part: [] for part in parts}
    initial_output_written = False

    local_bsa_m2: Dict[str, float] = {}
    patch_area_m2: Dict[str, float] = {}
    contact_area_m2: Dict[str, float] = {}
    r_s_m: Dict[str, float] = {}
    total_patch_area_m2: float = 0.0
    geometry_initialized = False

    psi_grid: Dict[str, np.ndarray] = {}
    dpsi_map: Dict[str, float] = {}

    state = {
        "R_state": {},
        "active": {},
        "Aw_prev": {},
        "Tclo_C": {part: 30.0 for part in parts},
        "Mliq_g": {part: 0.0 for part in parts},
        "Mvap_g": {part: 0.0 for part in parts},
        "Mbound_g": {part: 0.0 for part in parts},
        "Mclo_g": {part: 0.0 for part in parts},
        "contact_film_g": {part: 0.0 for part in cfg.interface.upper_skin_nodes if part in parts},
        "skin_reservoir_g": {part: 0.0 for part in cfg.interface.upper_skin_nodes if part in parts},
        "exposed_skin_g": {part: 0.0 for part in parts},
    }

    current_time = 0.0

    for step in schedule:
        dt = float(step["dt"])
        current_time += dt
        time_s.append(current_time)

        # geometric init if needed: do a dry trial step once to get BSA and local ordering
        if not geometry_initialized:
            dry_feedback = build_jos3_feedback_inputs(
                parts=parts,
                step=step,
                patches=cfg.patches,
                patch_area_m2={p: 1.0 for p in parts},
                Aw_guess={p: 0.0 for p in parts},
                Tclo_guess_C=state["Tclo_C"],
                Mliq_guess_g=state["Mliq_g"],
                Mclo_guess_g=state["Mclo_g"],
                total_patch_area_m2=0.0,
            )
            trial_model = copy.deepcopy(model)
            apply_jos3_boundary_conditions(
                trial_model,
                parts=parts,
                ta_map=dry_feedback["ta_base_map"],
                tr_map=dry_feedback["tr_base_map"],
                rh_map=dry_feedback["rh_base_map"],
                va_map=dry_feedback["va_base_map"],
                icl_map=dry_feedback["icl_wet_map"],
                par_value=step["par"],
            )
            trial_model.posture = str(step["posture"])
            trial_model.simulate(times=1, dtime=dt)
            init_results = trial_model.dict_results()

            for part in parts:
                local_bsa_m2[part] = _scalar_bsa(init_results, part)
                cov_frac = min(max(cfg.patches[part].clothing_coverage_fraction, 0.0), 1.0)
                patch_area_m2[part] = cov_frac * local_bsa_m2[part]
                contact_area_m2[part] = cfg.patches[part].bsa_contact_fraction * patch_area_m2[part]
                r_s_m[part] = equivalent_radius_from_area(contact_area_m2[part])

                p = cfg.patches[part]
                psi_grid[part] = np.linspace(0.0, 2.0 * np.pi, p.n_psi, endpoint=False)
                dpsi_map[part] = 2.0 * np.pi / p.n_psi

                state["R_state"][part] = np.full(p.n_psi, r_s_m[part] + p.eps_R, dtype=float)
                state["active"][part] = patch_area_m2[part] > 1e-12

                # Separate "contact/supply area" from "initial visible wet area".
                # The contact area controls the source radius and supply footprint.
                # The visible wet area can start from zero (or any smaller fraction) instead of
                # being forced to equal the contact area at t=0.
                state["Aw_prev"][part] = min(
                    max(p.initial_visible_wet_fraction * contact_area_m2[part], 0.0),
                    patch_area_m2[part],
                )
                state["Tclo_C"][part] = float(expand_part_value(step["ta"], parts)[part])

            total_patch_area_m2 = float(sum(patch_area_m2.values()))
            # Initial fiber-bound water: assume dry garment has equilibrated with the
            # initial ambient RH before the simulated exposure begins.
            init_rh_for_bound = expand_part_value(step["rh"], parts)
            for part in parts:
                p = cfg.patches[part]
                if (
                    patch_area_m2[part] > 1e-12
                    and p.clothing_coverage_fraction > 0.0
                ):
                    aw0 = min(max(float(init_rh_for_bound[part]) / 100.0, p.bound_water_aw_min), p.bound_water_aw_max)
                    Mbound0_g, _ = bound_water_equilibrium_g_for_patch(p, patch_area_m2[part], aw0)
                    state["Mbound_g"][part] = Mbound0_g
                else:
                    state["Mbound_g"][part] = 0.0

                state["Mclo_g"][part] = state["Mliq_g"][part] + state["Mvap_g"][part] + state["Mbound_g"][part]

            geometry_initialized = True

            if not initial_output_written:
                init_feedback = build_jos3_feedback_inputs(
                    parts=parts,
                    step=step,
                    patches=cfg.patches,
                    patch_area_m2=patch_area_m2,
                    Aw_guess=state["Aw_prev"],
                    Tclo_guess_C=state["Tclo_C"],
                    Mliq_guess_g=state["Mliq_g"],
                    Mclo_guess_g=state["Mclo_g"],
                    total_patch_area_m2=total_patch_area_m2,
                )

                init_ta_map = expand_part_value(step["ta"], parts)
                init_tr_map = expand_part_value(step["tr"], parts)
                init_rh_map = expand_part_value(step["rh"], parts)
                init_va_map = expand_part_value(step["va"], parts)

                for part in parts:
                    p = cfg.patches[part]
                    patch_area = patch_area_m2[part]
                    Aw0 = float(state["Aw_prev"][part])
                    liq_cap_areal = max(
                        1000.0 * p.rho * p.H * p.phi_e * p.liquid_holding_saturation * p.liquid_capacity_multiplier,
                        1e-9,
                    )
                    Mliq_cap0 = liq_cap_areal * patch_area
                    front_capacity0 = visible_full_wet_capacity_areal_g_m2_for_patch(p)
                    t_mrt0 = _latest_value_or_default(init_results, get_jos3_key("Tr", part), float(init_tr_map[part]))

                    patch_records[part].append(
                        {
                            "body_part": part,
                            "time_s": 0.0,
                            "t_skin_C": _latest_value(init_results, get_jos3_key("Tsk", part)),
                            "t_core_C": _latest_value(init_results, get_jos3_key("Tcr", part)),
                            "Tclo_C": state["Tclo_C"][part],
                            "t_air_C": float(init_ta_map[part]),
                            "t_mrt_C": t_mrt0,
                            "solar_W_m2": float(expand_part_value(step.get("solar_W_m2", 0.0), parts)[part]),
                            "rh_air_pct": float(init_rh_map[part]),
                            "v_air_m_s": float(init_va_map[part]),
                            "jos3_ta_eff_C": init_feedback["ta_eff_map"][part],
                            "jos3_tr_eff_C": init_feedback["tr_eff_map"][part],
                            "jos3_rh_eff_pct": init_feedback["rh_eff_map"][part],
                            "skin_wettedness_raw": _latest_value(init_results, get_jos3_key("Wet", part)),
                            "skin_wettedness_w": physical_skin_wettedness_for_coupling(
                                raw_wet=_latest_value(init_results, get_jos3_key("Wet", part)),
                                e_sweat_W=_latest_value(init_results, get_jos3_key("Esweat", part)),
                                t_skin_C=_latest_value(init_results, get_jos3_key("Tsk", part)),
                                ta_C=float(init_ta_map[part]),
                                rh_pct=float(init_rh_map[part]),
                            ),
                            "local_bsa_m2": local_bsa_m2[part],
                            "patch_area_m2": patch_area,
                            "contact_area_m2": contact_area_m2[part],
                            "r_s_m": r_s_m[part],
                            "clothing_coverage_fraction": cfg.patches[part].clothing_coverage_fraction,
                            "bsa_contact_fraction": cfg.patches[part].bsa_contact_fraction,
                            "initial_visible_wet_fraction": cfg.patches[part].initial_visible_wet_fraction,
                            "part_x_coord": part_coords[part][0],
                            "part_z_coord": part_coords[part][1],
                            "sweat_input_coverage_scale": 0.0 if patch_area <= 1e-12 else 1.0,
                            "own_inflow_unscaled_g_s": 0.0,
                            "jos3_segment_sweat_rate_g_s": 0.0,
                            "icl_dry_clo": init_feedback["icl_dry_map"][part],
                            "Mclo_eq_uncapped_for_MCt_g": init_feedback["Mclo_eq_map"][part],
                            "Mclo_eq_for_MCt_g": init_feedback["Mclo_eq_for_MCt_map"][part],
                            "MMC_eq_for_MCt_g": init_feedback["MMC_eq_for_MCt_map"][part],
                            "MC_t_clo": init_feedback["MC_t_map"][part],
                            "icl_wet_clo": init_feedback["icl_wet_map"][part],
                            "jos3_esweat_W": 0.0,
                            "jos3_sweat_rate_g_s": 0.0,
                            "jos3_sweat_rate_g_m2_s": 0.0,
                            "own_inflow_g_s": 0.0,
                            "effective_inflow_g_s": 0.0,
                            "is_clothing_covered": int(patch_area > 1e-12 and p.clothing_coverage_fraction > 0.0),
                            "interface_raw_sweat_source_g_s": 0.0,
                            "jos3_prelimit_sweat_command_g_s": 0.0,
                            "jos3_effective_sweat_evaporation_g_s": 0.0,
                            "interface_upper_source_g_s": 0.0,
                            "interface_lower_source_g_s": 0.0,
                            "interface_covered_source_g_s": 0.0,
                            "exposed_skin_source_g_s": 0.0,
                            "exposed_skin_area_m2": local_bsa_m2[part] * (1.0 - min(max(p.clothing_coverage_fraction, 0.0), 1.0)),
                            "exposed_skin_reservoir_g": 0.0,
                            "exposed_skin_wet_fraction": 0.0,
                            "exposed_skin_evaporation_potential_g_s": 0.0,
                            "exposed_skin_evaporation_step_g": 0.0,
                            "exposed_skin_drainage_release_step_g": 0.0,
                            "exposed_skin_to_skin_step_g": 0.0,
                            "exposed_skin_to_skin_side_step_g": 0.0,
                            "exposed_skin_to_contact_film_step_g": 0.0,
                            "exposed_skin_external_runoff_step_g": 0.0,
                            "exposed_skin_mass_balance_residual_g": 0.0,
                            "interface_clothing_input_g_s": 0.0,
                            "contact_film_reservoir_g": 0.0,
                            "contact_film_effective_fraction": 0.0,
                            "contact_film_evaporation_step_g": 0.0,
                            "contact_film_uptake_step_g": 0.0,
                            "contact_film_overflow_to_skin_step_g": 0.0,
                            "contact_film_external_runoff_step_g": 0.0,
                            "skin_side_reservoir_g": 0.0,
                            "skin_side_evaporation_step_g": 0.0,
                            "skin_side_drainage_release_step_g": 0.0,
                            "skin_side_to_exposed_skin_step_g": 0.0,
                            "skin_side_to_contact_film_step_g": 0.0,
                            "skin_side_external_runoff_step_g": 0.0,
                            "interface_routed_lower_step_g": 0.0,
                            "interface_mass_balance_residual_g": 0.0,
                            "Msw_g_m2_s": 0.0,
                            "A_wet_prev_m2": Aw0,
                            "A_dry_prev_m2": patch_area - Aw0,
                            "coverage_ratio_prev": (Aw0 / patch_area) if patch_area > 0 else 0.0,
                            "Mliq_prev_g": 0.0,
                            "Mvap_prev_g": 0.0,
                            "Mbound_prev_g": state["Mbound_g"][part],
                            "Mliq_g": state["Mliq_g"][part],
                            "Mvap_g": state["Mvap_g"][part],
                            "Mbound_g": state["Mbound_g"][part],
                            "Mclo_g": state["Mclo_g"][part],
                            "Mliq_cap_g": Mliq_cap0,
                            "liquid_capacity_areal_g_m2": liq_cap_areal,
                            "DeltaS": p.DeltaS,
                            "front_capacity_areal_g_m2": front_capacity0,
                            "front_dRdt_supply_mean_m_s": 0.0,
                            "front_dRdt_cap_mean_m_s": 0.0,
                            "front_dRdt_actual_mean_m_s": 0.0,
                            "front_supply_limited_fraction": np.nan,
                            "front_capillary_limited_fraction": np.nan,
                            "front_zero_growth_fraction": np.nan,
                            "Aw_front_model_m2": Aw0,
                            "Aw_mass_consistent_m2": 0.0,
                            "Aw_required_from_liquid_m2": 0.0,
                            "is_active": state["active"][part],
                            "Aw_i_m2": Aw0,
                            "Aw_i_over_local_bsa": (Aw0 / local_bsa_m2[part]) if local_bsa_m2[part] > 0 else 0.0,
                            "Aw_i_over_patch_area": (Aw0 / patch_area) if patch_area > 0 else np.nan,
                        }
                    )

                initial_output_written = True

        # fixed-point / Picard coupling iterations for this step
        n_outer = (
            max(cfg.patches[p].jos3_coupling_iterations for p in parts)
            + max(int(cfg.latent_energy.additional_fixed_point_iterations), 0)
        )
        state_start = {
            "R_state": {p: np.array(state["R_state"][p], dtype=float).copy() for p in parts},
            "active": {p: bool(state["active"][p]) for p in parts},
            "Aw_prev": {p: float(state["Aw_prev"][p]) for p in parts},
            "Tclo_C": {p: float(state["Tclo_C"][p]) for p in parts},
            "Mliq_g": {p: float(state["Mliq_g"][p]) for p in parts},
            "Mvap_g": {p: float(state["Mvap_g"][p]) for p in parts},
            "Mbound_g": {p: float(state.get("Mbound_g", {}).get(p, 0.0)) for p in parts},
            "Mclo_g": {p: float(state["Mclo_g"][p]) for p in parts},
            "contact_film_g": {p: float(state.get("contact_film_g", {}).get(p, 0.0)) for p in cfg.interface.upper_skin_nodes if p in parts},
            "skin_reservoir_g": {p: float(state.get("skin_reservoir_g", {}).get(p, 0.0)) for p in cfg.interface.upper_skin_nodes if p in parts},
            "exposed_skin_g": {p: float(state.get("exposed_skin_g", {}).get(p, 0.0)) for p in parts},
        }

        state_guess = {
            "R_state": {p: np.array(state_start["R_state"][p], dtype=float).copy() for p in parts},
            "active": {p: bool(state_start["active"][p]) for p in parts},
            "Aw_prev": {p: float(state_start["Aw_prev"][p]) for p in parts},
            "Tclo_C": {p: float(state_start["Tclo_C"][p]) for p in parts},
            "Mliq_g": {p: float(state_start["Mliq_g"][p]) for p in parts},
            "Mvap_g": {p: float(state_start["Mvap_g"][p]) for p in parts},
            "Mbound_g": {p: float(state_start.get("Mbound_g", {}).get(p, 0.0)) for p in parts},
            "Mclo_g": {p: float(state_start["Mclo_g"][p]) for p in parts},
            "contact_film_g": {p: float(state_start.get("contact_film_g", {}).get(p, 0.0)) for p in cfg.interface.upper_skin_nodes if p in parts},
            "skin_reservoir_g": {p: float(state_start.get("skin_reservoir_g", {}).get(p, 0.0)) for p in cfg.interface.upper_skin_nodes if p in parts},
            "exposed_skin_g": {p: float(state_start.get("exposed_skin_g", {}).get(p, 0.0)) for p in parts},
        }

        accepted_model = None
        accepted_results = None
        accepted_diag = None
        feedback_used = None
        latent_target_guess_g_s = {p: 0.0 for p in parts}
        latent_applied_target_g_s = {p: 0.0 for p in parts}
        latent_requested_correction_W = {p: 0.0 for p in parts}
        latent_reference = {p: {"e_sk_W": 0.0, "e_sweat_W": 0.0, "e_diffusion_W": 0.0} for p in parts}
        latent_iterations_used = 0
        latent_step_residual_abs_max_W = 0.0
        latent_step_all_parts_converged = True
        latent_step_correction_clipped = False
        minimum_outer_iterations = max(cfg.patches[p].jos3_coupling_iterations for p in parts)

        for _it in range(n_outer):
            latent_iterations_used = _it + 1
            feedback = build_jos3_feedback_inputs(
                parts=parts,
                step=step,
                patches=cfg.patches,
                patch_area_m2=patch_area_m2,
                Aw_guess=state_guess["Aw_prev"],
                Tclo_guess_C=state_guess["Tclo_C"],
                Mliq_guess_g=state_guess["Mliq_g"],
                Mclo_guess_g=state_guess["Mclo_g"],
                total_patch_area_m2=total_patch_area_m2,
            )

            trial_model = copy.deepcopy(model)
            apply_jos3_boundary_conditions(
                trial_model,
                parts=parts,
                ta_map=feedback["ta_eff_map"],
                tr_map=feedback["tr_eff_map"],
                rh_map=feedback["rh_eff_map"],
                va_map=feedback["va_base_map"],
                icl_map=feedback["icl_wet_map"],
                par_value=step["par"],
            )
            trial_model.posture = str(step["posture"])
            # Reconstruct the thermoregulatory sweat command from the SAME
            # pre-step physiological state used by JOS3 for this integration step.
            # Reconstructing it after simulate() would make
            # command(t) equal Esweat(t+dt) when evaporation was not capacity-limited
            # and introduced a one-step anticipatory shift at environment changes.
            jos3_prelimit_sweat_g_s = jos3_prelimit_sweat_command_g_s(trial_model, parts)
            latent_reference = jos3_pre_step_evaporation_components_W(trial_model, parts)

            original_ex_q = np.asarray(trial_model.ex_q, dtype=float).copy()
            latent_correction_W = {p: 0.0 for p in parts}
            for p in parts:
                jos3_effective_rate = max(
                    latent_reference[p]["e_sweat_W"] / JOS3_SWEAT_LATENT_HEAT_J_G,
                    0.0,
                )
                # The first iteration uses JOS3's effective sweating. Later
                # iterations use the relaxed evaporation predicted by the water network.
                requested_target_rate = (
                    jos3_effective_rate
                    if _it == 0
                    else max(latent_target_guess_g_s[p], 0.0)
                )
                (
                    requested_corr,
                    applied_corr,
                    applied_target_rate,
                    _was_clipped,
                ) = resolve_latent_correction_W(
                    jos3_effective_sweat_W=latent_reference[p]["e_sweat_W"],
                    requested_target_g_s=requested_target_rate,
                    max_abs_correction_W=cfg.latent_energy.max_abs_correction_W_per_part,
                )
                latent_requested_correction_W[p] = requested_corr
                latent_correction_W[p] = applied_corr
                latent_applied_target_g_s[p] = applied_target_rate
            original_ex_q = apply_jos3_skin_latent_correction_W(
                trial_model, parts, latent_correction_W
            )

            trial_model.simulate(times=1, dtime=dt)
            trial_results = trial_model.dict_results()
            # Do not persist the internal latent correction as a user heat gain.
            trial_model.ex_q = original_ex_q

            # Effective Esweat is JOS3's evaporative-capacity-limited heat-loss
            # result for the same step. It is retained for comparison while the
            # pre-limit command supplies the conserved liquid mass source.
            jos3_effective_sweat_g_s = {
                p: max(_latest_value(trial_results, get_jos3_key("Esweat", p)) / JOS3_SWEAT_LATENT_HEAT_J_G, 0.0)
                for p in parts
            }
            raw_sweat_source_g_s = jos3_prelimit_sweat_g_s
            coverage_map = {
                p: min(max(float(cfg.patches[p].clothing_coverage_fraction), 0.0), 1.0)
                for p in parts
            }
            exposed_downstream_contact_fraction = interface_contact_fraction_map(
                parts=parts,
                patches=cfg.patches,
                config=cfg.interface,
            )
            exposed_step = advance_exposed_skin_water_one_step(
                parts=parts,
                reservoir_state_g=state_start.get("exposed_skin_g", {}),
                anatomical_sweat_source_g_s=raw_sweat_source_g_s,
                local_bsa_m2=local_bsa_m2,
                clothing_coverage_fraction=coverage_map,
                t_skin_c={p: _latest_value(trial_results, get_jos3_key("Tsk", p)) for p in parts},
                t_air_c=expand_part_value(step["ta"], parts),
                rh_pct=expand_part_value(step["rh"], parts),
                air_speed_m_s=expand_part_value(step["va"], parts),
                dt_s=dt,
                config=cfg.exposed_skin,
                downstream_contact_fraction=exposed_downstream_contact_fraction,
                interface_nodes=set(cfg.interface.upper_skin_nodes),
                external_evaporation_cap_g_s_by_part=None,
            )
            exposed_to_ss_rate_g_s = {
                p: exposed_step.routed_to_skin_side_step_g.get(p, 0.0) / max(dt, 1.0e-12)
                for p in parts
            }
            exposed_to_cf_rate_g_s = {
                p: exposed_step.routed_to_contact_film_step_g.get(p, 0.0) / max(dt, 1.0e-12)
                for p in parts
            }
            interface_step = advance_skin_clothing_interface_one_step(
                parts=parts,
                raw_sweat_source_g_s=raw_sweat_source_g_s,
                patch_area_m2=patch_area_m2,
                patches=cfg.patches,
                contact_film_state_g=state_start.get("contact_film_g", {}),
                skin_reservoir_state_g=state_start.get("skin_reservoir_g", {}),
                t_skin_c={p: _latest_value(trial_results, get_jos3_key("Tsk", p)) for p in parts},
                t_air_c=expand_part_value(step["ta"], parts),
                rh_pct=expand_part_value(step["rh"], parts),
                air_speed_m_s=expand_part_value(step["va"], parts),
                dt_s=dt,
                config=cfg.interface,
                exposed_to_skin_side_g_s=exposed_to_ss_rate_g_s,
                exposed_to_contact_film_g_s=exposed_to_cf_rate_g_s,
            )

            state_new, part_diag, _ = evolve_clothing_one_step(
                parts=parts,
                step=step,
                results=trial_results,
                patches=cfg.patches,
                neighbor_graph=graph,
                part_coords=part_coords,
                local_bsa_m2=local_bsa_m2,
                patch_area_m2=patch_area_m2,
                contact_area_m2=contact_area_m2,
                r_s_m=r_s_m,
                psi_grid=psi_grid,
                dpsi_map=dpsi_map,
                total_patch_area_m2=total_patch_area_m2,
                state_start=state_start,
                prescribed_clothing_input_g_s=interface_step.clothing_input_g_s,
            )
            state_new["contact_film_g"] = dict(interface_step.contact_film_g)
            state_new["skin_reservoir_g"] = dict(interface_step.skin_reservoir_g)
            state_new["exposed_skin_g"] = dict(exposed_step.reservoir_g)
            if interface_step.skin is not None:
                for p, amount in interface_step.skin.routed_to_exposed_skin_step_g.items():
                    state_new["exposed_skin_g"][p] = (
                        max(float(state_new["exposed_skin_g"].get(p, 0.0)), 0.0)
                        + max(float(amount), 0.0)
                    )

            latent_actual_target_g_s: Dict[str, float] = {}
            latent_network_actual_target_g_s: Dict[str, float] = {}
            latent_direct_skin_g_s: Dict[str, float] = {}
            latent_clothing_g_s: Dict[str, float] = {}
            for p in parts:
                cf = interface_step.contact
                sr = interface_step.skin
                exposed_rate = exposed_step.evaporation_step_g.get(p, 0.0) / max(dt, 1.0e-12)
                contact_rate = 0.0 if cf is None else cf.evaporation_step_g.get(p, 0.0) / max(dt, 1.0e-12)
                skin_side_rate = 0.0 if sr is None else sr.evaporation_step_g.get(p, 0.0) / max(dt, 1.0e-12)
                clothing_rate = max(float(part_diag[p].get("mdot_evap_wet_actual_g_s", 0.0)), 0.0)
                direct_rate = max(exposed_rate + contact_rate + skin_side_rate, 0.0)
                network_target_rate = direct_rate
                latent_network_actual_target_g_s[p] = network_target_rate
                latent_direct_skin_g_s[p] = direct_rate
                latent_clothing_g_s[p] = clothing_rate
                latent_actual_target_g_s[p] = network_target_rate

            relax = min(max(float(cfg.latent_energy.relaxation), 0.0), 1.0)
            latent_target_guess_g_s = {
                p: (1.0 - relax) * max(latent_target_guess_g_s[p], 0.0)
                   + relax * latent_network_actual_target_g_s[p]
                for p in parts
            }

            for p in parts:
                cf = interface_step.contact
                sr = interface_step.skin
                part_diag[p].update({
                    "interface_raw_sweat_source_g_s": raw_sweat_source_g_s.get(p, 0.0),
                    "jos3_prelimit_sweat_command_g_s": jos3_prelimit_sweat_g_s.get(p, 0.0),
                    "jos3_effective_sweat_evaporation_g_s": jos3_effective_sweat_g_s.get(p, 0.0),
                    "jos3_pre_step_Esk_W": latent_reference[p].get("e_sk_W", 0.0),
                    "jos3_pre_step_Esweat_W": latent_reference[p].get("e_sweat_W", 0.0),
                    "jos3_pre_step_Ediffusion_W": latent_reference[p].get("e_diffusion_W", 0.0),
                    "network_direct_skin_evaporation_g_s": latent_direct_skin_g_s.get(p, 0.0),
                    "network_clothing_wet_evaporation_g_s": latent_clothing_g_s.get(p, 0.0),
                    "latent_replacement_fraction": 1.0,
                    "network_latent_target_evaporation_g_s": latent_actual_target_g_s.get(p, 0.0),
                    "latent_target_applied_g_s": latent_applied_target_g_s.get(p, 0.0),
                    "latent_heat_correction_applied_W": latent_correction_W.get(p, 0.0),
                    "latent_heat_correction_requested_W": latent_requested_correction_W.get(p, 0.0),
                    "latent_correction_was_clipped": int(
                        abs(
                            latent_requested_correction_W.get(p, 0.0)
                            - latent_correction_W.get(p, 0.0)
                        ) > 1.0e-12
                    ),
                    "latent_fixed_point_residual_W": (
                        latent_actual_target_g_s.get(p, 0.0)
                        - latent_applied_target_g_s.get(p, 0.0)
                    ) * JOS3_SWEAT_LATENT_HEAT_J_G,
                    "latent_fixed_point_converged": int(
                        abs(
                            (latent_actual_target_g_s.get(p, 0.0)
                             - latent_applied_target_g_s.get(p, 0.0))
                            * JOS3_SWEAT_LATENT_HEAT_J_G
                        ) <= float(cfg.latent_energy.convergence_tolerance_W)
                    ),
                    "latent_fixed_point_applicable": 1,
                    "latent_fixed_point_iteration": _it + 1,
                    "latent_fixed_point_tolerance_W": float(cfg.latent_energy.convergence_tolerance_W),
                    "interface_upper_source_g_s": max(raw_sweat_source_g_s.get(p, 0.0) * coverage_map[p], 0.0) if _auto_garment_region_role(p) == "upper" else 0.0,
                    "interface_lower_source_g_s": max(raw_sweat_source_g_s.get(p, 0.0) * coverage_map[p], 0.0) if _auto_garment_region_role(p) != "upper" else 0.0,
                    "interface_covered_source_g_s": max(raw_sweat_source_g_s.get(p, 0.0) * coverage_map[p], 0.0),
                    "exposed_skin_source_g_s": exposed_step.source_rate_g_s.get(p, 0.0),
                    "exposed_skin_area_m2": exposed_step.exposed_area_m2.get(p, 0.0),
                    "exposed_skin_reservoir_g": state_new.get("exposed_skin_g", {}).get(
                        p, exposed_step.reservoir_g.get(p, 0.0)
                    ),
                    "exposed_skin_wet_fraction": exposed_step.wet_fraction.get(p, 0.0),
                    "exposed_skin_evaporation_potential_g_s": exposed_step.evaporation_potential_g_s.get(p, 0.0),
                    "exposed_skin_evaporation_step_g": exposed_step.evaporation_step_g.get(p, 0.0),
                    "exposed_skin_drainage_release_step_g": exposed_step.drainage_release_step_g.get(p, 0.0),
                    "exposed_skin_to_skin_step_g": exposed_step.skin_to_skin_step_g.get(p, 0.0),
                    "exposed_skin_to_skin_side_step_g": exposed_step.routed_to_skin_side_step_g.get(p, 0.0),
                    "exposed_skin_to_contact_film_step_g": exposed_step.routed_to_contact_film_step_g.get(p, 0.0),
                    "exposed_skin_external_runoff_step_g": exposed_step.external_runoff_step_g.get(p, 0.0),
                    "exposed_skin_mass_balance_residual_g": exposed_step.mass_balance_residual_g,
                    "interface_clothing_input_g_s": interface_step.clothing_input_g_s.get(p, 0.0),
                    "contact_film_reservoir_g": interface_step.contact_film_g.get(p, 0.0),
                    "contact_film_effective_fraction": 0.0 if cf is None else cf.effective_contact_fraction.get(p, 0.0),
                    "contact_film_evaporation_step_g": 0.0 if cf is None else cf.evaporation_step_g.get(p, 0.0),
                    "contact_film_uptake_step_g": 0.0 if cf is None else cf.uptake_to_clothing_step_g.get(p, 0.0),
                    "contact_film_overflow_to_skin_step_g": 0.0 if cf is None else cf.overflow_to_skin_step_g.get(p, 0.0),
                    "contact_film_external_runoff_step_g": 0.0 if cf is None else cf.external_runoff_step_g.get(p, 0.0),
                    "skin_side_reservoir_g": interface_step.skin_reservoir_g.get(p, 0.0),
                    "skin_side_evaporation_step_g": 0.0 if sr is None else sr.evaporation_step_g.get(p, 0.0),
                    "skin_side_drainage_release_step_g": 0.0 if sr is None else sr.drainage_release_step_g.get(p, 0.0),
                    "skin_side_to_exposed_skin_step_g": 0.0 if sr is None else sr.routed_to_exposed_skin_step_g.get(p, 0.0),
                    "skin_side_to_contact_film_step_g": 0.0 if sr is None else sr.routed_to_contact_film_step_g.get(p, 0.0),
                    "skin_side_external_runoff_step_g": 0.0 if sr is None else sr.external_runoff_step_g.get(p, 0.0),
                    "interface_routed_lower_step_g": interface_step.routed_lower_step_g.get(p, 0.0),
                    "interface_mass_balance_residual_g": interface_step.combined_mass_balance_residual_g,
                })

            accepted_model = trial_model
            accepted_results = trial_results
            accepted_diag = part_diag
            feedback_used = feedback

            state_guess = state_new

            residuals_W = [
                abs(
                    (latent_actual_target_g_s.get(p, 0.0)
                     - latent_applied_target_g_s.get(p, 0.0))
                    * JOS3_SWEAT_LATENT_HEAT_J_G
                )
                for p in parts
            ]
            latent_step_residual_abs_max_W = max(residuals_W, default=0.0)
            latent_step_all_parts_converged = (
                latent_step_residual_abs_max_W
                <= float(cfg.latent_energy.convergence_tolerance_W)
            )
            latent_step_correction_clipped = any(
                int(part_diag[p].get("latent_correction_was_clipped", 0)) == 1
                for p in parts
            )
            if (
                latent_iterations_used >= minimum_outer_iterations
                and latent_step_all_parts_converged
            ):
                break

        # commit accepted end-of-step states
        model = accepted_model
        state = state_guess

        for part in parts:
            diag = dict(accepted_diag[part])

            patch_records[part].append(
                {
                    "body_part": part,
                    "time_s": current_time,
                    "t_skin_C": diag["t_skin_C"],
                    "t_core_C": diag["t_core_C"],
                    "Tclo_C": diag["Tclo_C"],
                    "t_air_C": diag["t_air_C"],
                    "t_mrt_C": diag["t_mrt_C"],
                    "solar_W_m2": diag["solar_W_m2"],
                    "rh_air_pct": diag["rh_air_pct"],
                    "v_air_m_s": diag["v_air_m_s"],
                    "jos3_ta_eff_C": feedback_used["ta_eff_map"][part],
                    "jos3_tr_eff_C": feedback_used["tr_eff_map"][part],
                    "jos3_rh_eff_pct": feedback_used["rh_eff_map"][part],
                    "skin_wettedness_raw": diag.get("skin_wettedness_raw", diag["skin_wettedness_w"]),
                    "skin_wettedness_w": diag["skin_wettedness_w"],
                    "local_bsa_m2": local_bsa_m2[part],
                    "patch_area_m2": patch_area_m2[part],
                    "contact_area_m2": contact_area_m2[part],
                    "r_s_m": r_s_m[part],
                    "clothing_coverage_fraction": cfg.patches[part].clothing_coverage_fraction,
                    "bsa_contact_fraction": cfg.patches[part].bsa_contact_fraction,
                    "initial_visible_wet_fraction": cfg.patches[part].initial_visible_wet_fraction,
                    "part_x_coord": part_coords[part][0],
                    "part_z_coord": part_coords[part][1],
                    "sweat_input_coverage_scale": diag.get("sweat_input_coverage_scale", np.nan),
                    "own_inflow_unscaled_g_s": diag.get("own_inflow_unscaled_g_s", np.nan),
                    "jos3_segment_sweat_rate_g_s": diag.get("jos3_segment_sweat_rate_g_s", np.nan),
                    "icl_dry_clo": feedback_used["icl_dry_map"][part],
                    "Mclo_eq_uncapped_for_MCt_g": feedback_used["Mclo_eq_map"][part],
                    "Mclo_eq_for_MCt_g": feedback_used["Mclo_eq_for_MCt_map"][part],
                    "MMC_eq_for_MCt_g": feedback_used["MMC_eq_for_MCt_map"][part],
                    "MC_t_clo": feedback_used["MC_t_map"][part],
                    "icl_wet_clo": feedback_used["icl_wet_map"][part],
                    "jos3_esweat_W": diag["jos3_esweat_W"],
                    "jos3_sweat_rate_g_s": diag["jos3_sweat_rate_g_s"],
                    "jos3_sweat_rate_g_m2_s": diag["jos3_sweat_rate_g_m2_s"],
                    "own_inflow_g_s": diag["own_inflow_g_s"],
                    "effective_inflow_g_s": diag["effective_inflow_g_s"],
                    "is_clothing_covered": int(patch_area_m2[part] > 1e-12 and cfg.patches[part].clothing_coverage_fraction > 0.0),
                    "interface_raw_sweat_source_g_s": diag.get("interface_raw_sweat_source_g_s", 0.0),
                    "jos3_prelimit_sweat_command_g_s": diag.get("jos3_prelimit_sweat_command_g_s", 0.0),
                    "jos3_effective_sweat_evaporation_g_s": diag.get("jos3_effective_sweat_evaporation_g_s", 0.0),
                    "jos3_pre_step_Esk_W": diag.get("jos3_pre_step_Esk_W", 0.0),
                    "jos3_pre_step_Esweat_W": diag.get("jos3_pre_step_Esweat_W", 0.0),
                    "jos3_pre_step_Ediffusion_W": diag.get("jos3_pre_step_Ediffusion_W", 0.0),
                    "network_direct_skin_evaporation_g_s": diag.get("network_direct_skin_evaporation_g_s", 0.0),
                    "network_clothing_wet_evaporation_g_s": diag.get("network_clothing_wet_evaporation_g_s", 0.0),
                    "latent_replacement_fraction": diag.get("latent_replacement_fraction", 1.0),
                    "network_latent_target_evaporation_g_s": diag.get("network_latent_target_evaporation_g_s", 0.0),
                    "latent_target_applied_g_s": diag.get("latent_target_applied_g_s", 0.0),
                    "latent_heat_correction_applied_W": diag.get("latent_heat_correction_applied_W", 0.0),
                    "latent_heat_correction_requested_W": diag.get("latent_heat_correction_requested_W", 0.0),
                    "latent_correction_was_clipped": diag.get("latent_correction_was_clipped", 0),
                    "latent_fixed_point_residual_W": diag.get("latent_fixed_point_residual_W", 0.0),
                    "latent_fixed_point_converged": diag.get("latent_fixed_point_converged", 1),
                    "latent_fixed_point_applicable": diag.get("latent_fixed_point_applicable", 0),
                    "latent_fixed_point_iterations_used": latent_iterations_used,
                    "latent_fixed_point_tolerance_W": float(cfg.latent_energy.convergence_tolerance_W),
                    "latent_step_residual_abs_max_W": latent_step_residual_abs_max_W,
                    "latent_step_all_parts_converged": int(latent_step_all_parts_converged),
                    "latent_step_correction_clipped": int(latent_step_correction_clipped),
                    "interface_upper_source_g_s": diag.get("interface_upper_source_g_s", 0.0),
                    "interface_lower_source_g_s": diag.get("interface_lower_source_g_s", 0.0),
                    "interface_covered_source_g_s": diag.get("interface_covered_source_g_s", 0.0),
                    "exposed_skin_source_g_s": diag.get("exposed_skin_source_g_s", 0.0),
                    "exposed_skin_area_m2": diag.get("exposed_skin_area_m2", 0.0),
                    "exposed_skin_reservoir_g": diag.get("exposed_skin_reservoir_g", 0.0),
                    "exposed_skin_wet_fraction": diag.get("exposed_skin_wet_fraction", 0.0),
                    "exposed_skin_evaporation_potential_g_s": diag.get("exposed_skin_evaporation_potential_g_s", 0.0),
                    "exposed_skin_evaporation_step_g": diag.get("exposed_skin_evaporation_step_g", 0.0),
                    "exposed_skin_drainage_release_step_g": diag.get("exposed_skin_drainage_release_step_g", 0.0),
                    "exposed_skin_to_skin_step_g": diag.get("exposed_skin_to_skin_step_g", 0.0),
                    "exposed_skin_to_skin_side_step_g": diag.get("exposed_skin_to_skin_side_step_g", 0.0),
                    "exposed_skin_to_contact_film_step_g": diag.get("exposed_skin_to_contact_film_step_g", 0.0),
                    "exposed_skin_external_runoff_step_g": diag.get("exposed_skin_external_runoff_step_g", 0.0),
                    "exposed_skin_mass_balance_residual_g": diag.get("exposed_skin_mass_balance_residual_g", 0.0),
                    "interface_clothing_input_g_s": diag.get("interface_clothing_input_g_s", diag["own_inflow_g_s"]),
                    "contact_film_reservoir_g": diag.get("contact_film_reservoir_g", 0.0),
                    "contact_film_effective_fraction": diag.get("contact_film_effective_fraction", 0.0),
                    "contact_film_evaporation_step_g": diag.get("contact_film_evaporation_step_g", 0.0),
                    "contact_film_uptake_step_g": diag.get("contact_film_uptake_step_g", 0.0),
                    "contact_film_overflow_to_skin_step_g": diag.get("contact_film_overflow_to_skin_step_g", 0.0),
                    "contact_film_external_runoff_step_g": diag.get("contact_film_external_runoff_step_g", 0.0),
                    "skin_side_reservoir_g": diag.get("skin_side_reservoir_g", 0.0),
                    "skin_side_evaporation_step_g": diag.get("skin_side_evaporation_step_g", 0.0),
                    "skin_side_drainage_release_step_g": diag.get("skin_side_drainage_release_step_g", 0.0),
                    "skin_side_to_exposed_skin_step_g": diag.get("skin_side_to_exposed_skin_step_g", 0.0),
                    "skin_side_to_contact_film_step_g": diag.get("skin_side_to_contact_film_step_g", 0.0),
                    "skin_side_external_runoff_step_g": diag.get("skin_side_external_runoff_step_g", 0.0),
                    "interface_routed_lower_step_g": diag.get("interface_routed_lower_step_g", 0.0),
                    "interface_mass_balance_residual_g": diag.get("interface_mass_balance_residual_g", 0.0),
                    "Msw_g_m2_s": diag["Msw_g_m2_s"],
                    "A_wet_prev_m2": diag["A_wet_prev_m2"],
                    "A_dry_prev_m2": diag["A_dry_prev_m2"],
                    "coverage_ratio_prev": diag["coverage_ratio_prev"],
                    "h_c_abl_W_m2_K": diag["h_c_abl_W_m2_K"],
                    "h_c_ag_W_m2_K": diag["h_c_ag_W_m2_K"],
                    "h_r_env_W_m2_K": diag["h_r_env_W_m2_K"],
                    "alpha_clo_solar": diag["alpha_clo_solar"],
                    "Q_solar_W": diag["Q_solar_W"],
                    "tclo_substeps": cfg.patches[part].tclo_substeps,
                    "tclo_relaxation": cfg.patches[part].tclo_relaxation,
                    "max_dTclo_per_substep_C": cfg.patches[part].max_dTclo_per_substep_C,
                    "jos3_coupling_iterations": cfg.patches[part].jos3_coupling_iterations,
                    "h_m_abl_m_s": diag["h_m_abl_m_s"],
                    "h_m_ag_m_s": diag["h_m_ag_m_s"],
                    "h_m_clo_m_s": diag["h_m_clo_m_s"],
                    "h_m_evap_total_m_s": diag["h_m_evap_total_m_s"],
                    "q_lat_demand_W": diag["q_lat_demand_W"],
                    "q_lat_limit_W": diag["q_lat_limit_W"],
                    "evap_energy_scale": diag["evap_energy_scale"],
                    "liquid_fill_fraction_wet_zone": diag["liquid_fill_fraction_wet_zone"],
                    "beta_surface_vapor_activity": diag["beta_surface_vapor_activity"],
                    "beta_effective_evap_area": diag["beta_effective_evap_area"],
                    "liquid_surface_activity": diag["liquid_surface_activity"],
                    "A_evap_eff_m2": diag["A_evap_eff_m2"],
                    "w_surface_eff": diag["w_surface_eff"],
                    "mdot_evap_wet_potential_total_g_s": diag["mdot_evap_wet_potential_total_g_s"],
                    "liquid_connectivity_crit": diag["liquid_connectivity_crit"],
                    "surface_vapor_activity_exponent": diag["surface_vapor_activity_exponent"],
                    "effective_evap_area_exponent": diag["effective_evap_area_exponent"],
                    "water_vapor_diffusivity_m2_s": diag["water_vapor_diffusivity_m2_s"],
                    "vapor_tortuosity": diag["vapor_tortuosity"],
                    "w_air": diag["w_air"],
                    "w_skin_sat": diag["w_skin_sat"],
                    "RH_clo_eq_dry": diag["RH_clo_eq_dry"],
                    "w_clo_eq_dry": diag["w_clo_eq_dry"],
                    "mdot_e_wet_potential_g_m2_s": diag["mdot_e_wet_potential_g_m2_s"],
                    "mdot_e_wet_effective_g_m2_s": diag["mdot_e_wet_effective_g_m2_s"],
                    "mdot_evap_wet_actual_g_s": diag["mdot_evap_wet_actual_g_s"],
                    "mdot_sorp_dry_potential_g_s": diag["mdot_sorp_dry_potential_g_s"],
                    "mdot_sorp_dry_actual_g_s": diag["mdot_sorp_dry_actual_g_s"],
                    "mdot_desorp_dry_potential_g_s": diag["mdot_desorp_dry_potential_g_s"],
                    "mdot_desorp_dry_actual_g_s": diag["mdot_desorp_dry_actual_g_s"],
                    "Q_skin_W": diag["Q_skin_W"],
                    "Q_env_conv_W": diag["Q_env_conv_W"],
                    "Q_env_lw_W": diag["Q_env_lw_W"],
                    "q_lat_W": diag["q_lat_W"],
                    "Mliq_prev_g": diag["Mliq_prev_g"],
                    "Mvap_prev_g": diag["Mvap_prev_g"],
                    "Mbound_prev_g": diag.get("Mbound_prev_g", 0.0),
                    "own_inflow_g_s": diag["own_inflow_g_s"],
                    "effective_inflow_g_s": diag["effective_inflow_g_s"],
                    "spill_diverted_inflow_g_s": diag["spill_diverted_inflow_g_s"],
                    "effective_inflow_over_own": diag["effective_inflow_over_own"],
                    "Mliq_g": diag["Mliq_g"],
                    "Mvap_g": diag["Mvap_g"],
                    "Mbound_g": diag.get("Mbound_g", 0.0),
                    "Mclo_g": diag["Mclo_g"],
                    "Mliq_areal_g_m2": diag.get("Mliq_areal_g_m2", np.nan),
                    "Mvap_areal_g_m2": diag.get("Mvap_areal_g_m2", np.nan),
                    "Mbound_areal_g_m2": diag.get("Mbound_areal_g_m2", np.nan),
                    "Mclo_areal_g_m2": diag.get("Mclo_areal_g_m2", np.nan),
                    "dry_mass_areal_g_m2": diag.get("dry_mass_areal_g_m2", np.nan),
                    "mmc_ratio_to_dry_mass": diag.get("mmc_ratio_to_dry_mass", np.nan),
                    "DeltaS": diag.get("DeltaS", np.nan),
                    "surface_full_wet_mmc_fraction": diag.get("surface_full_wet_mmc_fraction", np.nan),
                    "visible_full_wet_capacity_areal_g_m2": diag.get("visible_full_wet_capacity_areal_g_m2", np.nan),
                    "MMC_areal_g_m2": diag.get("MMC_areal_g_m2", np.nan),
                    "MMC_local_g": diag.get("MMC_local_g", np.nan),
                    "Mclo_over_MMC": diag.get("Mclo_over_MMC", np.nan),
                    "excess_over_MMC_g": diag.get("excess_over_MMC_g", 0.0),
                    "drip_loss_step_g": diag.get("drip_loss_step_g", 0.0),
                    "drip_loss_g_s": diag.get("drip_loss_g_s", 0.0),
                    "drip_loss_mmc_step_g": diag.get("drip_loss_mmc_step_g", 0.0),
                    "drip_after_redist_g": diag.get("drip_after_redist_g", 0.0),
                    "Mvap_cap_g": diag.get("Mvap_cap_g", np.nan),
                    "Mvap_eq_target_g": diag.get("Mvap_eq_target_g", np.nan),
                    "Mbound_eq_target_g": diag.get("Mbound_eq_target_g", np.nan),
                    "bound_water_transfer_g_per_substep": diag.get("bound_water_transfer_g_per_substep", np.nan),
                    "bound_water_aw": diag.get("bound_water_aw", np.nan),
                    "bound_water_mr_eq_kgkg": diag.get("bound_water_mr_eq_kgkg", np.nan),
                    "bound_water_Xm_kgkg": diag.get("bound_water_Xm_kgkg", np.nan),
                    "bound_water_C": diag.get("bound_water_C", np.nan),
                    "bound_water_K": diag.get("bound_water_K", np.nan),
                    "bound_water_tau_s": diag.get("bound_water_tau_s", np.nan),
                    "vapor_equilibrium_transfer_g_per_substep": diag.get("vapor_equilibrium_transfer_g_per_substep", np.nan),
                    "A_vapor_capacity_equiv_m2": diag.get("A_vapor_capacity_equiv_m2", np.nan),
                    "capillary_redist_net_g": diag.get("capillary_redist_net_g", 0.0),
                    "capillary_redist_gross_g": diag.get("capillary_redist_gross_g", 0.0),
                    "Mliq_cap_g": diag["Mliq_cap_g"],
                    "liquid_capacity_areal_g_m2": diag["liquid_capacity_areal_g_m2"],
                    "front_capacity_areal_g_m2": diag.get("front_capacity_areal_g_m2", np.nan),
                    "front_dRdt_supply_mean_m_s": diag.get("front_dRdt_supply_mean_m_s", np.nan),
                    "front_dRdt_cap_mean_m_s": diag.get("front_dRdt_cap_mean_m_s", np.nan),
                    "front_dRdt_actual_mean_m_s": diag.get("front_dRdt_actual_mean_m_s", np.nan),
                    "front_supply_limited_fraction": diag.get("front_supply_limited_fraction", np.nan),
                    "front_capillary_limited_fraction": diag.get("front_capillary_limited_fraction", np.nan),
                    "front_zero_growth_fraction": diag.get("front_zero_growth_fraction", np.nan),
                    "Aw_required_from_liquid_m2": diag["Aw_required_from_liquid_m2"],
                    "is_active": diag["is_active"],
                    "Aw_i_m2": diag["Aw_i_m2"],
                    "Aw_i_over_local_bsa": diag["Aw_i_over_local_bsa"],
                    "Aw_i_over_patch_area": diag["Aw_i_over_patch_area"],
                }
            )

    patch_results = {part: pd.DataFrame(records) for part, records in patch_records.items()}
    physiology_df = pd.concat(patch_results.values(), ignore_index=True)

    aggregate_df = pd.DataFrame({"time_s": np.asarray(time_s, dtype=float)})
    total_Aw = np.zeros(len(time_s), dtype=float)
    total_patch_area = 0.0
    total_bsa_area = 0.0
    total_Mclo = np.zeros(len(time_s), dtype=float)
    total_Mliq = np.zeros(len(time_s), dtype=float)
    total_Mvap = np.zeros(len(time_s), dtype=float)
    total_Mbound = np.zeros(len(time_s), dtype=float)
    total_drip = np.zeros(len(time_s), dtype=float)
    total_excess_over_MMC = np.zeros(len(time_s), dtype=float)
    total_MMC = np.zeros(len(time_s), dtype=float)

    # optional summary metrics from JOS3-led outputs
    t_skin_mean = np.zeros(len(time_s), dtype=float)
    t_core_mean = np.zeros(len(time_s), dtype=float)
    wet_mean = np.zeros(len(time_s), dtype=float)

    for part in parts:
        df = patch_results[part]
        total_Aw += df["Aw_i_m2"].to_numpy()
        total_Mliq += df["Mliq_g"].to_numpy()
        total_Mvap += df["Mvap_g"].to_numpy()
        if "Mbound_g" in df.columns:
            total_Mbound += pd.to_numeric(df["Mbound_g"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        total_Mclo += df["Mclo_g"].to_numpy()
        if "drip_loss_step_g" in df.columns:
            drip_arr = pd.to_numeric(df["drip_loss_step_g"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            total_drip += drip_arr
        if "excess_over_MMC_g" in df.columns:
            excess_arr = pd.to_numeric(df["excess_over_MMC_g"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            total_excess_over_MMC += excess_arr
        if "MMC_local_g" in df.columns:
            mmc_series = pd.to_numeric(df["MMC_local_g"], errors="coerce")
            finite_mmc = mmc_series[np.isfinite(mmc_series)]
            fill_mmc = float(finite_mmc.iloc[0]) if len(finite_mmc) else 0.0
            mmc_arr = mmc_series.fillna(fill_mmc).to_numpy(dtype=float)
            total_MMC += mmc_arr
        t_skin_mean += local_bsa_m2[part] * df["t_skin_C"].to_numpy()
        t_core_mean += local_bsa_m2[part] * df["t_core_C"].to_numpy()
        wet_mean += local_bsa_m2[part] * df["skin_wettedness_w"].to_numpy()
        total_patch_area += patch_area_m2[part]
        total_bsa_area += local_bsa_m2[part]

    if total_bsa_area > 0:
        t_skin_mean /= total_bsa_area
        t_core_mean /= total_bsa_area
        wet_mean /= total_bsa_area

    idx_max = int(np.argmax(total_Aw))
    Aw_max_total = float(total_Aw[idx_max])
    tm_total = float(time_s[idx_max])

    aggregate_df["Aw_total_m2"] = total_Aw
    aggregate_df["Aw_total_over_patch_area_sum"] = total_Aw / total_patch_area if total_patch_area > 0 else np.zeros_like(total_Aw)
    aggregate_df["Mliq_total_g"] = total_Mliq
    aggregate_df["Mvap_total_g"] = total_Mvap
    aggregate_df["Mbound_total_g"] = total_Mbound
    aggregate_df["Mclo_total_g"] = total_Mclo
    aggregate_df["MMC_total_g"] = total_MMC
    aggregate_df["Mclo_total_over_MMC"] = np.where(
        total_MMC > 1e-12,
        total_Mclo / total_MMC,
        np.nan,
    )
    aggregate_df["excess_over_MMC_total_g"] = np.nan_to_num(total_excess_over_MMC, nan=0.0)
    aggregate_df["drip_loss_step_total_g"] = np.nan_to_num(total_drip, nan=0.0)
    aggregate_df["drip_loss_cum_total_g"] = np.cumsum(aggregate_df["drip_loss_step_total_g"].to_numpy(dtype=float))

    # Explicit raw JOS3 sweat output. The clothing-facing sweat field is not
    # aggregated because it represents clothing input rather than the full
    # anatomical-segment source.
    aggregate_df["jos3_raw_sweat_rate_total_g_s"] = (
        physiology_df.groupby("time_s")["jos3_segment_sweat_rate_g_s"]
        .sum(min_count=1)
        .reindex(aggregate_df["time_s"])
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    aggregate_df["t_skin_mean_C"] = t_skin_mean
    aggregate_df["t_core_mean_C"] = t_core_mean
    aggregate_df["skin_wettedness_mean"] = wet_mean

    # Interface aggregate water-flow terms (zero-filled at t=0).
    interface_sum_cols = [
        "interface_raw_sweat_source_g_s",
        "jos3_prelimit_sweat_command_g_s",
        "jos3_effective_sweat_evaporation_g_s",
        "interface_upper_source_g_s",
        "interface_lower_source_g_s",
        "interface_covered_source_g_s",
        "exposed_skin_source_g_s",
        "exposed_skin_reservoir_g",
        "exposed_skin_evaporation_step_g",
        "exposed_skin_drainage_release_step_g",
        "exposed_skin_to_skin_step_g",
        "exposed_skin_to_skin_side_step_g",
        "exposed_skin_to_contact_film_step_g",
        "exposed_skin_external_runoff_step_g",
        "interface_clothing_input_g_s",
        "contact_film_reservoir_g",
        "contact_film_evaporation_step_g",
        "contact_film_uptake_step_g",
        "contact_film_overflow_to_skin_step_g",
        "contact_film_external_runoff_step_g",
        "skin_side_reservoir_g",
        "skin_side_evaporation_step_g",
        "skin_side_drainage_release_step_g",
        "skin_side_to_exposed_skin_step_g",
        "skin_side_to_contact_film_step_g",
        "skin_side_external_runoff_step_g",
        "interface_routed_lower_step_g",
    ]
    for col in interface_sum_cols:
        if col in physiology_df.columns:
            vals = (
                physiology_df.groupby("time_s")[col]
                .sum(min_count=1)
                .reindex(aggregate_df["time_s"])
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            aggregate_df[f"{col}_total"] = vals

    # Use the interface raw source as the authoritative whole-body JOS3
    # sweat source. This includes both covered and fully exposed body regions.
    if "interface_raw_sweat_source_g_s_total" in aggregate_df.columns:
        aggregate_df["jos3_raw_sweat_rate_total_g_s"] = aggregate_df[
            "interface_raw_sweat_source_g_s_total"
        ].to_numpy(dtype=float)

    # Public aliases use rate-before-total naming for readability.
    for internal_col, public_col in [
        ("interface_covered_source_g_s_total", "interface_covered_source_rate_total_g_s"),
        ("exposed_skin_source_g_s_total", "exposed_skin_source_rate_total_g_s"),
        ("interface_clothing_input_g_s_total", "interface_clothing_input_rate_total_g_s"),
    ]:
        if internal_col in aggregate_df.columns:
            aggregate_df[public_col] = aggregate_df[internal_col].to_numpy(dtype=float)

    # ------------------------------------------------------------
    # Latent-energy coupling ledger
    # ------------------------------------------------------------
    latent_sum_columns = [
        "jos3_pre_step_Esk_W",
        "jos3_pre_step_Esweat_W",
        "jos3_pre_step_Ediffusion_W",
        "network_direct_skin_evaporation_g_s",
        "network_clothing_wet_evaporation_g_s",
        "network_latent_target_evaporation_g_s",
        "latent_target_applied_g_s",
        "latent_heat_correction_applied_W",
        "latent_heat_correction_requested_W",
    ]
    for col in latent_sum_columns:
        if col in physiology_df.columns:
            aggregate_df[col + "_total"] = (
                physiology_df.groupby("time_s")[col]
                .sum(min_count=1)
                .reindex(aggregate_df["time_s"])
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
    if "latent_fixed_point_residual_W" in physiology_df.columns:
        aggregate_df["latent_fixed_point_residual_abs_max_W"] = (
            physiology_df.assign(_abs_latent_res=physiology_df["latent_fixed_point_residual_W"].abs())
            .groupby("time_s")["_abs_latent_res"]
            .max()
            .reindex(aggregate_df["time_s"])
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
    if "latent_fixed_point_converged" in physiology_df.columns:
        aggregate_df["latent_fixed_point_all_parts_converged"] = (
            physiology_df.groupby("time_s")["latent_fixed_point_converged"]
            .min()
            .reindex(aggregate_df["time_s"])
            .fillna(1)
            .astype(int)
            .to_numpy()
        )
    if "latent_fixed_point_iterations_used" in physiology_df.columns:
        aggregate_df["latent_fixed_point_iterations_used"] = (
            physiology_df.groupby("time_s")["latent_fixed_point_iterations_used"]
            .max()
            .reindex(aggregate_df["time_s"])
            .fillna(0)
            .astype(int)
            .to_numpy()
        )
    if "latent_fixed_point_applicable" in physiology_df.columns:
        aggregate_df["latent_fixed_point_applicable"] = (
            physiology_df.groupby("time_s")["latent_fixed_point_applicable"]
            .max()
            .reindex(aggregate_df["time_s"])
            .fillna(0)
            .astype(int)
            .to_numpy()
        )
    if "latent_fixed_point_tolerance_W" in physiology_df.columns:
        aggregate_df["latent_fixed_point_tolerance_W"] = (
            physiology_df.groupby("time_s")["latent_fixed_point_tolerance_W"]
            .max()
            .reindex(aggregate_df["time_s"])
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
    if "latent_correction_was_clipped" in physiology_df.columns:
        aggregate_df["latent_correction_any_part_clipped"] = (
            physiology_df.groupby("time_s")["latent_correction_was_clipped"]
            .max()
            .reindex(aggregate_df["time_s"])
            .fillna(0)
            .astype(int)
            .to_numpy()
        )
    if "network_latent_target_evaporation_g_s_total" in aggregate_df.columns:
        aggregate_df["network_latent_target_heat_W_total"] = (
            aggregate_df["network_latent_target_evaporation_g_s_total"].to_numpy(dtype=float)
            * JOS3_SWEAT_LATENT_HEAT_J_G
        )
    if "latent_target_applied_g_s_total" in aggregate_df.columns:
        aggregate_df["latent_target_applied_heat_W_total"] = (
            aggregate_df["latent_target_applied_g_s_total"].to_numpy(dtype=float)
            * JOS3_SWEAT_LATENT_HEAT_J_G
        )
    if "jos3_pre_step_Esweat_W_total" in aggregate_df.columns and "network_latent_target_heat_W_total" in aggregate_df.columns:
        aggregate_df["latent_heat_replacement_difference_W_total"] = (
            aggregate_df["network_latent_target_heat_W_total"].to_numpy(dtype=float)
            - aggregate_df["jos3_pre_step_Esweat_W_total"].to_numpy(dtype=float)
        )
    if (
        "jos3_pre_step_Esk_W_total" in aggregate_df.columns
        and "jos3_pre_step_Esweat_W_total" in aggregate_df.columns
        and "jos3_pre_step_Ediffusion_W_total" in aggregate_df.columns
    ):
        aggregate_df["jos3_evaporation_component_identity_residual_W_total"] = (
            aggregate_df["jos3_pre_step_Esk_W_total"].to_numpy(dtype=float)
            - aggregate_df["jos3_pre_step_Esweat_W_total"].to_numpy(dtype=float)
            - aggregate_df["jos3_pre_step_Ediffusion_W_total"].to_numpy(dtype=float)
        )
    if (
        "jos3_pre_step_Esweat_W_total" in aggregate_df.columns
        and "latent_target_applied_heat_W_total" in aggregate_df.columns
        and "latent_heat_correction_applied_W_total" in aggregate_df.columns
    ):
        aggregate_df["latent_applied_energy_identity_residual_W_total"] = (
            aggregate_df["jos3_pre_step_Esweat_W_total"].to_numpy(dtype=float)
            - aggregate_df["latent_target_applied_heat_W_total"].to_numpy(dtype=float)
            - aggregate_df["latent_heat_correction_applied_W_total"].to_numpy(dtype=float)
        )

    # ------------------------------------------------------------
    # Sweat-fate and water-balance ledger
    # ------------------------------------------------------------
    dt_arr = aggregate_df["time_s"].diff().fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)

    # The interface raw source should equal the raw JOS3 source. Keep both names
    # because one identifies the physiology output and the other identifies the
    # boundary ledger entry.
    if "interface_raw_sweat_source_g_s_total" not in aggregate_df.columns:
        aggregate_df["interface_raw_sweat_source_g_s_total"] = aggregate_df["jos3_raw_sweat_rate_total_g_s"]

    rate_to_cum = {
        "jos3_raw_sweat_rate_total_g_s": "jos3_raw_sweat_cum_total_g",
        "interface_covered_source_rate_total_g_s": "interface_covered_source_cum_total_g",
        "exposed_skin_source_rate_total_g_s": "exposed_skin_source_cum_total_g",
        "interface_clothing_input_rate_total_g_s": "interface_clothing_input_cum_total_g",
    }
    for rate_col, cum_col in rate_to_cum.items():
        if rate_col in aggregate_df.columns:
            aggregate_df[cum_col] = np.cumsum(
                aggregate_df[rate_col].to_numpy(dtype=float) * dt_arr
            )

    # Exposed-skin network storage and sinks.
    aggregate_df["exposed_skin_water_storage_total_g"] = aggregate_df.get(
        "exposed_skin_reservoir_g_total", pd.Series(0.0, index=aggregate_df.index)
    ).to_numpy(dtype=float)
    exposed_evap_step = aggregate_df.get(
        "exposed_skin_evaporation_step_g_total", pd.Series(0.0, index=aggregate_df.index)
    ).to_numpy(dtype=float)
    exposed_to_ss_step = aggregate_df.get(
        "exposed_skin_to_skin_side_step_g_total", pd.Series(0.0, index=aggregate_df.index)
    ).to_numpy(dtype=float)
    exposed_to_cf_step = aggregate_df.get(
        "exposed_skin_to_contact_film_step_g_total", pd.Series(0.0, index=aggregate_df.index)
    ).to_numpy(dtype=float)
    exposed_runoff_step = aggregate_df.get(
        "exposed_skin_external_runoff_step_g_total", pd.Series(0.0, index=aggregate_df.index)
    ).to_numpy(dtype=float)
    skin_side_to_exposed_step = aggregate_df.get(
        "skin_side_to_exposed_skin_step_g_total", pd.Series(0.0, index=aggregate_df.index)
    ).to_numpy(dtype=float)
    exposed_to_interface_step = exposed_to_ss_step + exposed_to_cf_step
    aggregate_df["exposed_skin_evaporation_cum_total_g"] = np.cumsum(exposed_evap_step)
    aggregate_df["exposed_skin_to_skin_side_cum_total_g"] = np.cumsum(exposed_to_ss_step)
    aggregate_df["exposed_skin_to_contact_film_cum_total_g"] = np.cumsum(exposed_to_cf_step)
    aggregate_df["exposed_skin_to_interface_cum_total_g"] = np.cumsum(exposed_to_interface_step)
    aggregate_df["exposed_skin_to_garment_cum_total_g"] = aggregate_df["exposed_skin_to_interface_cum_total_g"]
    aggregate_df["skin_side_to_exposed_skin_cum_total_g"] = np.cumsum(skin_side_to_exposed_step)
    aggregate_df["exposed_skin_external_runoff_cum_total_g"] = np.cumsum(exposed_runoff_step)
    exposed_source_cum = aggregate_df.get(
        "exposed_skin_source_cum_total_g", pd.Series(0.0, index=aggregate_df.index)
    ).to_numpy(dtype=float)
    exposed_storage = aggregate_df["exposed_skin_water_storage_total_g"].to_numpy(dtype=float)
    exposed_storage0 = float(exposed_storage[0]) if len(exposed_storage) else 0.0
    aggregate_df["exposed_skin_water_balance_residual_total_g"] = (
        exposed_storage0
        + exposed_source_cum
        + aggregate_df["skin_side_to_exposed_skin_cum_total_g"].to_numpy(dtype=float)
        - aggregate_df["exposed_skin_evaporation_cum_total_g"].to_numpy(dtype=float)
        - aggregate_df["exposed_skin_to_interface_cum_total_g"].to_numpy(dtype=float)
        - aggregate_df["exposed_skin_external_runoff_cum_total_g"].to_numpy(dtype=float)
        - exposed_storage
    )

    # Interface storage on the skin side of the garment.
    contact_storage = aggregate_df.get("contact_film_reservoir_g_total", pd.Series(0.0, index=aggregate_df.index)).to_numpy(dtype=float)
    skin_storage = aggregate_df.get("skin_side_reservoir_g_total", pd.Series(0.0, index=aggregate_df.index)).to_numpy(dtype=float)
    aggregate_df["skin_interface_water_storage_total_g"] = contact_storage + skin_storage

    # Interface sinks and external losses. Drainage release, overflow and waist
    # capture are internal transfers and therefore are not counted as final sinks.
    contact_evap = aggregate_df.get("contact_film_evaporation_step_g_total", pd.Series(0.0, index=aggregate_df.index)).to_numpy(dtype=float)
    skin_evap = aggregate_df.get("skin_side_evaporation_step_g_total", pd.Series(0.0, index=aggregate_df.index)).to_numpy(dtype=float)
    contact_runoff = aggregate_df.get("contact_film_external_runoff_step_g_total", pd.Series(0.0, index=aggregate_df.index)).to_numpy(dtype=float)
    skin_runoff = aggregate_df.get("skin_side_external_runoff_step_g_total", pd.Series(0.0, index=aggregate_df.index)).to_numpy(dtype=float)

    aggregate_df["skin_interface_evaporation_step_total_g"] = contact_evap + skin_evap
    aggregate_df["skin_surface_runoff_step_total_g"] = contact_runoff + skin_runoff
    aggregate_df["skin_interface_evaporation_cum_total_g"] = np.cumsum(aggregate_df["skin_interface_evaporation_step_total_g"].to_numpy(dtype=float))
    aggregate_df["skin_surface_runoff_cum_total_g"] = np.cumsum(aggregate_df["skin_surface_runoff_step_total_g"].to_numpy(dtype=float))

    # Clothing water exchange rates. Sorption is an ambient-water source, while
    # wet evaporation and dry desorption are clothing-water sinks.
    for src_col, dst_col in [
        ("mdot_evap_wet_actual_g_s", "clothing_wet_evaporation_rate_total_g_s"),
        ("mdot_sorp_dry_actual_g_s", "clothing_dry_sorption_rate_total_g_s"),
        ("mdot_desorp_dry_actual_g_s", "clothing_dry_desorption_rate_total_g_s"),
    ]:
        if src_col in physiology_df.columns:
            aggregate_df[dst_col] = (
                physiology_df.groupby("time_s")[src_col]
                .sum(min_count=1)
                .reindex(aggregate_df["time_s"])
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
        else:
            aggregate_df[dst_col] = 0.0

    for rate_col, cum_col in [
        ("clothing_wet_evaporation_rate_total_g_s", "clothing_wet_evaporation_cum_total_g"),
        ("clothing_dry_sorption_rate_total_g_s", "clothing_dry_sorption_cum_total_g"),
        ("clothing_dry_desorption_rate_total_g_s", "clothing_dry_desorption_cum_total_g"),
    ]:
        aggregate_df[cum_col] = np.cumsum(
            aggregate_df[rate_col].to_numpy(dtype=float) * dt_arr
        )

    # Interface balance.  Water arriving from exposed skin is an additional
    # interface source, not a new physiological source.  It must be included here
    # and retained as a sink in the exposed-skin balance so the internal transfer
    # cancels exactly in the whole-domain ledger.
    covered_cum = aggregate_df.get("interface_covered_source_cum_total_g", pd.Series(0.0, index=aggregate_df.index)).to_numpy(dtype=float)
    exposed_to_interface_cum = aggregate_df.get("exposed_skin_to_interface_cum_total_g", pd.Series(0.0, index=aggregate_df.index)).to_numpy(dtype=float)
    skin_side_to_exposed_cum = aggregate_df.get("skin_side_to_exposed_skin_cum_total_g", pd.Series(0.0, index=aggregate_df.index)).to_numpy(dtype=float)
    clothing_input_cum = aggregate_df.get("interface_clothing_input_cum_total_g", pd.Series(0.0, index=aggregate_df.index)).to_numpy(dtype=float)
    interface_evap_cum = aggregate_df["skin_interface_evaporation_cum_total_g"].to_numpy(dtype=float)
    skin_runoff_cum = aggregate_df["skin_surface_runoff_cum_total_g"].to_numpy(dtype=float)
    interface_storage = aggregate_df["skin_interface_water_storage_total_g"].to_numpy(dtype=float)
    interface_storage0 = float(interface_storage[0]) if len(interface_storage) else 0.0
    aggregate_df["interface_total_source_cum_total_g"] = covered_cum + exposed_to_interface_cum
    aggregate_df["interface_water_balance_residual_total_g"] = (
        interface_storage0
        + covered_cum
        + exposed_to_interface_cum
        - interface_evap_cum
        - clothing_input_cum
        - skin_side_to_exposed_cum
        - skin_runoff_cum
        - interface_storage
    )

    # Clothing balance includes humidity sorption/desorption because clothing
    # water is not source-tagged after it enters the textile.
    mclo = aggregate_df["Mclo_total_g"].to_numpy(dtype=float)
    mclo0 = float(mclo[0]) if len(mclo) else 0.0
    aggregate_df["clothing_water_balance_residual_total_g"] = (
        mclo0
        + clothing_input_cum
        + aggregate_df["clothing_dry_sorption_cum_total_g"].to_numpy(dtype=float)
        - aggregate_df["clothing_wet_evaporation_cum_total_g"].to_numpy(dtype=float)
        - aggregate_df["clothing_dry_desorption_cum_total_g"].to_numpy(dtype=float)
        - aggregate_df["drip_loss_cum_total_g"].to_numpy(dtype=float)
        - mclo
    )

    # Whole modeled water domain: exposed skin + skin-clothing interface +
    # clothing.  Internal exposed-skin-to-interface and interface-to-clothing
    # transfers cancel by construction.
    aggregate_df["modeled_water_domain_balance_residual_total_g"] = (
        aggregate_df["exposed_skin_water_balance_residual_total_g"].to_numpy(dtype=float)
        + aggregate_df["interface_water_balance_residual_total_g"].to_numpy(dtype=float)
        + aggregate_df["clothing_water_balance_residual_total_g"].to_numpy(dtype=float)
    )
    aggregate_df["combined_sweat_fate_balance_residual_g"] = aggregate_df[
        "modeled_water_domain_balance_residual_total_g"
    ].to_numpy(dtype=float)
    water_throughput_scale = np.maximum(
        aggregate_df.get("jos3_raw_sweat_cum_total_g", pd.Series(0.0, index=aggregate_df.index)).to_numpy(dtype=float)
        + abs(mclo0)
        + aggregate_df["clothing_dry_sorption_cum_total_g"].to_numpy(dtype=float),
        1.0,
    )
    aggregate_df["combined_sweat_fate_balance_relative_residual"] = (
        aggregate_df["combined_sweat_fate_balance_residual_g"].to_numpy(dtype=float)
        / water_throughput_scale
    )

    patch_output_columns = [
        "body_part", "time_s", "t_skin_C", "t_core_C", "Tclo_C",
        "t_air_C", "t_mrt_C", "rh_air_pct", "v_air_m_s",
        "jos3_ta_eff_C", "jos3_tr_eff_C", "jos3_rh_eff_pct",
        "skin_wettedness_w", "local_bsa_m2", "patch_area_m2",
        "contact_area_m2", "clothing_coverage_fraction", "icl_dry_clo",
        "icl_wet_clo", "jos3_prelimit_sweat_command_g_s",
        "jos3_effective_sweat_evaporation_g_s",
        "network_direct_skin_evaporation_g_s",
        "network_clothing_wet_evaporation_g_s", "latent_target_applied_g_s",
        "latent_heat_correction_applied_W", "latent_fixed_point_residual_W",
        "latent_fixed_point_converged", "interface_clothing_input_g_s",
        "exposed_skin_reservoir_g", "exposed_skin_evaporation_step_g",
        "exposed_skin_external_runoff_step_g", "contact_film_reservoir_g",
        "contact_film_evaporation_step_g", "contact_film_uptake_step_g",
        "contact_film_external_runoff_step_g", "skin_side_reservoir_g",
        "skin_side_evaporation_step_g", "skin_side_external_runoff_step_g",
        "mdot_evap_wet_actual_g_s", "mdot_sorp_dry_actual_g_s",
        "mdot_desorp_dry_actual_g_s", "Mliq_g", "Mvap_g", "Mbound_g",
        "Mclo_g", "MMC_local_g", "Mclo_over_MMC", "drip_loss_step_g",
        "capillary_redist_net_g", "front_dRdt_supply_mean_m_s",
        "front_dRdt_cap_mean_m_s", "front_dRdt_actual_mean_m_s",
        "Aw_i_m2", "Aw_i_over_patch_area", "interface_mass_balance_residual_g",
        "exposed_skin_mass_balance_residual_g",
    ]
    patch_output_columns = [
        column for column in patch_output_columns if column in physiology_df.columns
    ]
    physiology_output = physiology_df.loc[:, patch_output_columns].copy()
    patch_output = {
        part: physiology_output.loc[
            physiology_output["body_part"] == part
        ].reset_index(drop=True)
        for part in parts
    }

    aggregate_output_columns = [
        "time_s", "t_skin_mean_C", "t_core_mean_C", "skin_wettedness_mean",
        "Aw_total_m2", "Aw_total_over_patch_area_sum", "Mliq_total_g",
        "Mvap_total_g", "Mbound_total_g", "Mclo_total_g", "MMC_total_g",
        "Mclo_total_over_MMC", "drip_loss_step_total_g",
        "drip_loss_cum_total_g", "jos3_raw_sweat_rate_total_g_s",
        "jos3_raw_sweat_cum_total_g", "interface_covered_source_rate_total_g_s",
        "interface_covered_source_cum_total_g", "exposed_skin_source_rate_total_g_s",
        "exposed_skin_source_cum_total_g", "interface_clothing_input_rate_total_g_s",
        "interface_clothing_input_cum_total_g", "exposed_skin_water_storage_total_g",
        "exposed_skin_evaporation_cum_total_g",
        "exposed_skin_external_runoff_cum_total_g",
        "skin_interface_water_storage_total_g",
        "skin_interface_evaporation_cum_total_g", "skin_surface_runoff_cum_total_g",
        "clothing_wet_evaporation_rate_total_g_s",
        "clothing_wet_evaporation_cum_total_g",
        "clothing_dry_sorption_rate_total_g_s",
        "clothing_dry_sorption_cum_total_g",
        "clothing_dry_desorption_rate_total_g_s",
        "clothing_dry_desorption_cum_total_g",
        "exposed_skin_water_balance_residual_total_g",
        "interface_water_balance_residual_total_g",
        "clothing_water_balance_residual_total_g",
        "combined_sweat_fate_balance_residual_g",
        "combined_sweat_fate_balance_relative_residual",
        "latent_fixed_point_residual_abs_max_W",
        "latent_fixed_point_all_parts_converged",
        "latent_fixed_point_iterations_used", "latent_correction_any_part_clipped",
        "network_direct_skin_evaporation_g_s_total",
        "network_clothing_wet_evaporation_g_s_total",
        "latent_target_applied_g_s_total", "latent_heat_correction_applied_W_total",
    ]
    aggregate_output_columns = [
        column for column in aggregate_output_columns if column in aggregate_df.columns
    ]
    aggregate_output = aggregate_df.loc[:, aggregate_output_columns].copy()
    aggregate_output.attrs["time_of_maximum_wetted_area_s"] = tm_total
    aggregate_output.attrs["maximum_wetted_area_m2"] = Aw_max_total
    aggregate_output.attrs["total_clothing_area_m2"] = total_patch_area

    return physiology_output, patch_output, aggregate_output
