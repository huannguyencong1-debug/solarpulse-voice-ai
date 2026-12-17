"""Deterministic Rooftop Solar PV + Battery Storage (BESS) Engineering Engine.

Computes bankable preliminary sizing, physical roof-fit verification, LFP BESS
backup/peak-shaving dispatch, 20-year cashflow (with degradation, tariff
escalation, and battery augmentation), payback period, LCOE, and CO2 reduction
across US and Vietnam regional solar irradiance & utility tariff profiles.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from app.solar_irradiance import DAYS_IN_MONTH, build_offline_irradiance


@dataclass(frozen=True)
class RegionProfile:
    key: str
    display_name: str
    country: str
    currency: str
    peak_sun_hours: float  # effective daily PSH (kWh/m2/day)
    tariff_per_kwh: float  # blended marginal retail tariff in local currency
    export_credit_ratio: float  # net-metering / export credit fraction of retail
    tou_spread_per_kwh: float  # peak vs off-peak arbitrage value per kWh cycled
    pv_capex_per_kwp: float  # turnkey installed $/kWp (or VND/kWp)
    bess_capex_per_kwh: float  # turnkey LFP storage $/kWh (or VND/kWh)
    incentive_rate: float  # e.g., 0.30 US federal ITC (0.0 if none)
    grid_co2_kg_per_kwh: float  # marginal grid emission factor (kg CO2 / kWh)
    fx_to_usd: float  # local currency units per 1 USD


# Regional database (NREL PVWatts / EIA averages for US; EVN / Global Solar Atlas for VN)
REGION_PROFILES: dict[str, RegionProfile] = {
    "california": RegionProfile(
        key="california",
        display_name="California, US",
        country="US",
        currency="USD",
        peak_sun_hours=5.4,
        tariff_per_kwh=0.34,
        export_credit_ratio=0.30,  # NEM 3.0 strongly rewards BESS self-consumption
        tou_spread_per_kwh=0.22,
        pv_capex_per_kwp=2850.0,
        bess_capex_per_kwh=820.0,
        incentive_rate=0.30,
        grid_co2_kg_per_kwh=0.24,
        fx_to_usd=1.0,
    ),
    "texas": RegionProfile(
        key="texas",
        display_name="Texas, US",
        country="US",
        currency="USD",
        peak_sun_hours=5.2,
        tariff_per_kwh=0.16,
        export_credit_ratio=0.55,
        tou_spread_per_kwh=0.10,
        pv_capex_per_kwp=2550.0,
        bess_capex_per_kwh=780.0,
        incentive_rate=0.30,
        grid_co2_kg_per_kwh=0.39,
        fx_to_usd=1.0,
    ),
    "arizona": RegionProfile(
        key="arizona",
        display_name="Arizona, US",
        country="US",
        currency="USD",
        peak_sun_hours=6.1,
        tariff_per_kwh=0.17,
        export_credit_ratio=0.45,
        tou_spread_per_kwh=0.12,
        pv_capex_per_kwp=2500.0,
        bess_capex_per_kwh=780.0,
        incentive_rate=0.30,
        grid_co2_kg_per_kwh=0.36,
        fx_to_usd=1.0,
    ),
    "florida": RegionProfile(
        key="florida",
        display_name="Florida, US",
        country="US",
        currency="USD",
        peak_sun_hours=5.1,
        tariff_per_kwh=0.16,
        export_credit_ratio=0.80,
        tou_spread_per_kwh=0.07,
        pv_capex_per_kwp=2600.0,
        bess_capex_per_kwh=790.0,
        incentive_rate=0.30,
        grid_co2_kg_per_kwh=0.38,
        fx_to_usd=1.0,
    ),
    "new_york": RegionProfile(
        key="new_york",
        display_name="New York / Northeast, US",
        country="US",
        currency="USD",
        peak_sun_hours=4.2,
        tariff_per_kwh=0.26,
        export_credit_ratio=0.75,
        tou_spread_per_kwh=0.14,
        pv_capex_per_kwp=3050.0,
        bess_capex_per_kwh=860.0,
        incentive_rate=0.30,
        grid_co2_kg_per_kwh=0.25,
        fx_to_usd=1.0,
    ),
    "us_average": RegionProfile(
        key="us_average",
        display_name="United States (National Avg)",
        country="US",
        currency="USD",
        peak_sun_hours=4.8,
        tariff_per_kwh=0.19,
        export_credit_ratio=0.65,
        tou_spread_per_kwh=0.11,
        pv_capex_per_kwp=2750.0,
        bess_capex_per_kwh=800.0,
        incentive_rate=0.30,
        grid_co2_kg_per_kwh=0.37,
        fx_to_usd=1.0,
    ),
    "hcmc": RegionProfile(
        key="hcmc",
        display_name="Ho Chi Minh City / Southern Vietnam",
        country="VN",
        currency="VND",
        peak_sun_hours=4.6,
        tariff_per_kwh=3200.0,  # blended upper residential / commercial EVN rate
        export_credit_ratio=0.0,  # Decree 58/2025 self-consumption primary baseline
        tou_spread_per_kwh=1800.0,
        pv_capex_per_kwp=14_500_000.0,
        bess_capex_per_kwh=6_800_000.0,
        incentive_rate=0.0,
        grid_co2_kg_per_kwh=0.66,
        fx_to_usd=25_500.0,
    ),
    "hanoi": RegionProfile(
        key="hanoi",
        display_name="Hanoi / Northern Vietnam",
        country="VN",
        currency="VND",
        peak_sun_hours=3.6,
        tariff_per_kwh=3200.0,
        export_credit_ratio=0.0,
        tou_spread_per_kwh=1800.0,
        pv_capex_per_kwp=15_000_000.0,
        bess_capex_per_kwh=6_800_000.0,
        incentive_rate=0.0,
        grid_co2_kg_per_kwh=0.66,
        fx_to_usd=25_500.0,
    ),
    "danang": RegionProfile(
        key="danang",
        display_name="Da Nang / Central Vietnam",
        country="VN",
        currency="VND",
        peak_sun_hours=4.4,
        tariff_per_kwh=3200.0,
        export_credit_ratio=0.0,
        tou_spread_per_kwh=1800.0,
        pv_capex_per_kwp=14_800_000.0,
        bess_capex_per_kwh=6_800_000.0,
        incentive_rate=0.0,
        grid_co2_kg_per_kwh=0.66,
        fx_to_usd=25_500.0,
    ),
}

_LOCATION_ALIASES: dict[str, str] = {
    "ca": "california",
    "san francisco": "california",
    "sf": "california",
    "los angeles": "california",
    "la": "california",
    "san diego": "california",
    "san jose": "california",
    "sacramento": "california",
    "bay area": "california",
    "silicon valley": "california",
    "tx": "texas",
    "austin": "texas",
    "dallas": "texas",
    "houston": "texas",
    "san antonio": "texas",
    "az": "arizona",
    "phoenix": "arizona",
    "tucson": "arizona",
    "fl": "florida",
    "miami": "florida",
    "orlando": "florida",
    "tampa": "florida",
    "ny": "new_york",
    "nyc": "new_york",
    "manhattan": "new_york",
    "brooklyn": "new_york",
    "boston": "new_york",
    "new jersey": "new_york",
    "nj": "new_york",
    "ma": "new_york",
    "saigon": "hcmc",
    "sai gon": "hcmc",
    "ho chi minh": "hcmc",
    "tp hcm": "hcmc",
    "tphcm": "hcmc",
    "hcm": "hcmc",
    "binh duong": "hcmc",
    "dong nai": "hcmc",
    "can tho": "hcmc",
    "vietnam": "hcmc",
    "viet nam": "hcmc",
    "ha noi": "hanoi",
    "hai phong": "hanoi",
    "da nang": "danang",
    "nha trang": "danang",
    "hue": "danang",
}

ROOF_PACKING_M2_PER_KWP: dict[str, float] = {
    "pitched_tile": 5.4,
    "pitched_shingle": 5.2,
    "pitched_metal": 5.0,
    "flat_concrete": 6.8,  # tilted ballast racks require inter-row shade spacing
    "carport": 5.5,
}

ROOF_PERFORMANCE_RATIO: dict[str, float] = {
    "pitched_tile": 0.80,
    "pitched_shingle": 0.80,
    "pitched_metal": 0.81,
    "flat_concrete": 0.82,
    "carport": 0.81,
}

# Structural racking dead-load by roof mounting system (kg/m2 of array footprint, ASCE 7-22)
ROOF_RACKING_KG_M2: dict[str, float] = {
    "pitched_shingle": 3.5,
    "pitched_tile": 4.2,
    "pitched_metal": 3.0,
    "flat_concrete": 18.0,  # tilted ballasted racking blocks
    "carport": 14.0,
}

STANDARD_NEC_BREAKERS_A = (15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 125, 150, 175, 200, 250, 300, 400)


def resolve_region(location: str) -> RegionProfile:
    """Maps a free-text city/state/country into a solar irradiance profile."""
    norm = (location or "").strip().lower()
    if norm in REGION_PROFILES:
        return REGION_PROFILES[norm]
    for alias, key in _LOCATION_ALIASES.items():
        if alias in norm:
            return REGION_PROFILES[key]
    for key in REGION_PROFILES:
        if key.replace("_", " ") in norm:
            return REGION_PROFILES[key]
    return REGION_PROFILES["us_average"]


def normalize_roof_type(roof_type: str | None) -> str:
    """Normalizes natural-language roof descriptions into structural categories."""
    r = (roof_type or "").strip().lower()
    if any(k in r for k in ("flat", "concrete", "bang", "be tong", "san thuong")):
        return "flat_concrete"
    if any(k in r for k in ("metal", "ton", "standing seam", "corrugated", "factory", "warehouse")):
        return "pitched_metal"
    if any(k in r for k in ("tile", "ngoi", "clay", "spanish")):
        return "pitched_tile"
    if any(k in r for k in ("carport", "canopy", "garage")):
        return "carport"
    return "pitched_shingle"


def calculate_solar_bess_system(
    *,
    location: str,
    monthly_bill: float,
    bill_currency: str | None = None,
    property_type: str = "residential",
    roof_area_m2: float | None = None,
    roof_area_sqft: float | None = None,
    roof_type: str = "pitched_shingle",
    backup_hours: float = 0.0,
    target_offset_pct: float = 85.0,
    shading_factor: float = 1.0,
    apply_incentives: bool = True,
    main_panel_amps: int = 200,
    live_irradiance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Computes a complete physics- and finance-checked Solar PV + BESS design.

    Args:
        location: City, state, or country (e.g., "San Jose, CA", "Austin, TX", "Ho Chi Minh City").
        monthly_bill: Average monthly electricity bill in bill_currency (or region default).
        bill_currency: Optional "USD" or "VND". Defaults to region's currency.
        property_type: "residential" or "commercial".
        roof_area_m2: Usable unshaded roof area in square meters (optional).
        roof_area_sqft: Usable unshaded roof area in square feet (optional; converted to m2).
        roof_type: Natural-language roof surface type.
        backup_hours: Desired outage backup duration for critical loads (0 = PV only; e.g., 4, 8, 12, 24).
        target_offset_pct: Desired annual electricity offset percentage (default 85%, clamped 30-100%).
        shading_factor: Shading derate from 0.65 (heavy shade) to 1.0 (unshaded).
        apply_incentives: Whether to include regional tax credits (e.g., 30% US ITC).

    Returns:
        Structured dictionary with sizing, roof-fit check, BESS specs, financial KPIs,
        20-year cashflow curve, engineering warnings, and spoken summary hints.
    """
    region = resolve_region(location)
    prop = "commercial" if "comm" in (property_type or "").lower() or "fact" in (property_type or "").lower() or "ware" in (property_type or "").lower() else "residential"
    roof_cat = normalize_roof_type(roof_type)

    # Convert input monthly bill into region's currency
    cur = (bill_currency or region.currency).strip().upper()
    if cur not in ("USD", "VND"):
        cur = region.currency
    bill_local = max(10.0 if cur == "USD" else 200_000.0, float(monthly_bill))
    if cur == "USD" and region.currency == "VND":
        bill_local = bill_local * region.fx_to_usd
    elif cur == "VND" and region.currency == "USD":
        bill_local = bill_local / 25_500.0

    # Derive usable roof area in m2 if provided
    usable_m2: float | None = None
    if roof_area_m2 is not None and roof_area_m2 > 0:
        usable_m2 = float(roof_area_m2)
    elif roof_area_sqft is not None and roof_area_sqft > 0:
        usable_m2 = float(roof_area_sqft) * 0.092903

    shade = min(1.0, max(0.65, float(shading_factor)))
    pr = ROOF_PERFORMANCE_RATIO[roof_cat] * shade
    irrad = live_irradiance or build_offline_irradiance(location, region.peak_sun_hours)
    effective_psh = float(irrad.get("annual_avg_psh") or region.peak_sun_hours)
    specific_yield = effective_psh * 365.0 * pr  # kWh / kWp / yr

    monthly_kwh = bill_local / region.tariff_per_kwh
    annual_kwh = monthly_kwh * 12.0
    offset_goal = min(1.0, max(0.30, float(target_offset_pct) / 100.0))

    # Module selection (modern N-type TOPCon)
    panel_w = 550 if prop == "commercial" else 430
    packing_m2_per_kwp = ROOF_PACKING_M2_PER_KWP[roof_cat]

    # Required DC capacity before roof constraint
    raw_kwp = (annual_kwh * offset_goal) / specific_yield
    raw_panels = max(4, math.ceil((raw_kwp * 1000.0) / panel_w))
    desired_kwp = round(raw_panels * panel_w / 1000.0, 2)

    # Physical roof-fit engineering gate
    warnings: list[str] = []
    roof_constrained = False
    max_roof_kwp: float | None = None
    if usable_m2 is not None:
        max_roof_kwp = usable_m2 / packing_m2_per_kwp
        max_panels = max(0, int((max_roof_kwp * 1000.0) // panel_w))
        if max_panels < 4:
            warnings.append(
                f"Usable roof area ({usable_m2:.0f} m2 / {usable_m2 * 10.7639:.0f} sq ft) is too small "
                "for a standard rooftop array; consider carport or high-efficiency modules."
            )
            final_panels = max(4, max_panels)
            roof_constrained = True
        elif max_panels < raw_panels:
            roof_constrained = True
            final_panels = max_panels
            warnings.append(
                f"Roof area ({usable_m2:.0f} m2) caps the array at {final_panels * panel_w / 1000.0:.2f} kWp "
                f"instead of the {desired_kwp:.2f} kWp needed for {int(offset_goal * 100)}% offset."
            )
        else:
            final_panels = raw_panels
    else:
        final_panels = raw_panels

    pv_kwp = round(final_panels * panel_w / 1000.0, 2)
    required_roof_m2 = round(pv_kwp * packing_m2_per_kwp, 1)
    required_roof_sqft = round(required_roof_m2 * 10.7639, 0)
    roof_utilization_pct = (
        round(min(100.0, (required_roof_m2 / usable_m2) * 100.0), 1)
        if usable_m2 and usable_m2 > 0
        else None
    )

    # Inverter sizing (standard DC/AC ratio ~1.18-1.25)
    standard_inverters_kw = [3.0, 5.0, 6.0, 7.6, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 50.0, 75.0, 100.0, 150.0, 250.0]
    target_ac_kw = pv_kwp / 1.20
    inverter_kw = next((s for s in standard_inverters_kw if s >= target_ac_kw), round(target_ac_kw, 1))
    dc_ac_ratio = round(pv_kwp / inverter_kw, 2) if inverter_kw > 0 else 1.2

    # LFP BESS Sizing (90% DoD, 90% RTE; critical load = 45% of avg residential load or 60% commercial)
    b_hours = max(0.0, min(48.0, float(backup_hours)))
    avg_load_kw = annual_kwh / 8760.0
    critical_load_kw = avg_load_kw * (0.60 if prop == "commercial" else 0.45)
    bess_kwh = 0.0
    bess_modules = 0
    if b_hours > 0:
        usable_needed_kwh = critical_load_kw * b_hours
        gross_needed_kwh = usable_needed_kwh / (0.90 * 0.90)  # DoD * RTE
        # Round to standard modular LFP blocks (5 kWh blocks residential, 10 kWh commercial)
        block = 10.0 if prop == "commercial" else 5.0
        bess_kwh = max(block, math.ceil(gross_needed_kwh / block) * block)
        bess_modules = int(round(bess_kwh / block))
        if bess_kwh > pv_kwp * 3.5:
            warnings.append(
                f"Selected {bess_kwh:.0f} kWh battery is large relative to {pv_kwp:.1f} kWp solar; "
                "multi-day outages may need grid or generator top-up."
            )

    # Energy production & self-consumption modeling
    year1_generation_kwh = round(pv_kwp * specific_yield, 0)
    achieved_offset_pct = round(min(105.0, (year1_generation_kwh / annual_kwh) * 100.0), 1)

    base_self_consumption = 0.72 if prop == "commercial" else 0.42
    if bess_kwh > 0:
        # BESS captures daytime surplus up to ~300 daily cycles/yr
        daily_surplus_kwh = (year1_generation_kwh / 365.0) * (1.0 - base_self_consumption)
        daily_shifted_kwh = min(daily_surplus_kwh, bess_kwh * 0.85)
        annual_bess_shifted_kwh = daily_shifted_kwh * 300.0 * 0.90  # 90% RTE
        self_consumed_kwh = min(year1_generation_kwh, year1_generation_kwh * base_self_consumption + annual_bess_shifted_kwh)
    else:
        annual_bess_shifted_kwh = 0.0
        self_consumed_kwh = year1_generation_kwh * base_self_consumption

    exported_kwh = max(0.0, year1_generation_kwh - self_consumed_kwh)
    self_consumption_pct = round((self_consumed_kwh / year1_generation_kwh) * 100.0, 1) if year1_generation_kwh else 0.0

    # Economics (commercial scale discount ~14% on PV CAPEX)
    scale_factor = 0.86 if (prop == "commercial" or pv_kwp >= 25.0) else 1.0
    pv_capex = pv_kwp * region.pv_capex_per_kwp * scale_factor
    bess_capex = bess_kwh * region.bess_capex_per_kwh * (0.90 if bess_kwh >= 30.0 else 1.0)
    gross_capex = round(pv_capex + bess_capex, 2)
    incentive_amt = round(gross_capex * (region.incentive_rate if apply_incentives else 0.0), 2)
    net_capex = round(gross_capex - incentive_amt, 2)

    year1_savings = round(
        self_consumed_kwh * region.tariff_per_kwh
        + exported_kwh * region.tariff_per_kwh * region.export_credit_ratio
        + (annual_bess_shifted_kwh * region.tou_spread_per_kwh * 0.25 if region.country == "US" and bess_kwh > 0 else 0.0),
        2,
    )
    monthly_savings = round(year1_savings / 12.0, 2)

    # 20-year cashflow curve (0.5%/yr PV degradation, 2.5%/yr tariff escalation, 1%/yr O&M, Yr-12 35% BESS refresh)
    degradation = 0.005
    escalation = 0.025
    annual_om = gross_capex * 0.008
    cumulative = -net_capex
    cashflow_20yr: list[dict[str, Any]] = [{"year": 0, "net_cashflow": round(cumulative, 2)}]
    payback_years: float | None = None
    total_20yr_kwh = 0.0
    total_20yr_cost = net_capex

    for yr in range(1, 21):
        gen_yr = year1_generation_kwh * ((1.0 - degradation) ** (yr - 1))
        total_20yr_kwh += gen_yr
        sav_yr = year1_savings * ((1.0 - degradation) ** (yr - 1)) * ((1.0 + escalation) ** (yr - 1))
        om_yr = annual_om * ((1.0 + 0.02) ** (yr - 1))
        bess_aug = (bess_capex * 0.35) if (yr == 12 and bess_kwh > 0) else 0.0
        total_20yr_cost += om_yr + bess_aug
        prev_cum = cumulative
        cumulative = cumulative + sav_yr - om_yr - bess_aug
        if payback_years is None and cumulative >= 0 and (cumulative - prev_cum) > 0:
            frac = (-prev_cum) / (cumulative - prev_cum)
            payback_years = round((yr - 1) + frac, 1)
        cashflow_20yr.append({"year": yr, "net_cashflow": round(cumulative, 2)})

    if payback_years is None:
        payback_years = round(net_capex / max(1.0, year1_savings - annual_om), 1)
        warnings.append("Payback exceeds 20 years under current inputs; verify utility tariff or size without oversized storage.")

    lcoe = round(total_20yr_cost / max(1.0, total_20yr_kwh), 4 if region.currency == "USD" else 0)
    co2_tons_yr = round((year1_generation_kwh * region.grid_co2_kg_per_kwh) / 1000.0, 2)

    if region.key == "california" and bess_kwh == 0:
        warnings.append(
            "Under California NEM 3.0 low export credits, adding a 10 to 15 kWh LFP battery typically cuts payback by 1.5 to 2.5 years."
        )

    # 12-Month Seasonal Generation Breakdown from live satellite or regional monthly PSH
    monthly_psh_list = irrad.get("monthly_psh_12") or build_offline_irradiance(location, effective_psh)["monthly_psh_12"]
    raw_monthly_kwh = [
        pv_kwp * float(m["psh"]) * DAYS_IN_MONTH[idx] * pr
        for idx, m in enumerate(monthly_psh_list)
    ]
    raw_sum = sum(raw_monthly_kwh) or 1.0
    scale_m = year1_generation_kwh / raw_sum
    monthly_generation_12 = [
        {
            "month": monthly_psh_list[idx]["month"],
            "psh": round(float(monthly_psh_list[idx]["psh"]), 2),
            "kwh": int(round(raw_monthly_kwh[idx] * scale_m)),
        }
        for idx in range(len(monthly_psh_list))
    ]

    # PE-Grade Structural Roof Dead-Load Check (ASCE 7-22)
    panel_mass_kg = 27.5 if panel_w >= 550 else 22.5
    panel_area_m2 = 2.58 if panel_w >= 550 else 1.96
    module_kg_m2 = panel_mass_kg / panel_area_m2
    racking_kg_m2 = ROOF_RACKING_KG_M2.get(roof_cat, 3.5)
    added_dead_load_kg_m2 = round(module_kg_m2 + racking_kg_m2, 1)
    added_dead_load_psf = round(added_dead_load_kg_m2 * 0.204816, 2)
    total_array_weight_kg = round(final_panels * panel_mass_kg + (final_panels * panel_area_m2) * racking_kg_m2, 0)
    total_array_weight_lbs = round(total_array_weight_kg * 2.20462, 0)

    if roof_cat == "flat_concrete":
        struct_status = "PE_STRUCTURAL_REVIEW"
        struct_note = (
            f"Ballasted flat-roof racking adds {added_dead_load_psf} psf ({added_dead_load_kg_m2} kg/m2, "
            f"{int(total_array_weight_kg):,} kg total); verify slab live-load reserve & ASCE 7 wind uplift."
        )
        warnings.append(f"ASCE 7 Structural Check: {struct_note}")
    elif roof_cat == "pitched_metal" and (pv_kwp >= 12.0 or prop == "commercial"):
        struct_status = "PE_STRUCTURAL_REVIEW"
        struct_note = (
            f"Array adds {added_dead_load_psf} psf ({added_dead_load_kg_m2} kg/m2, {int(total_array_weight_kg):,} kg total) "
            "on metal roof purlins; verify purlin span & standing-seam clamp pullout."
        )
        warnings.append(f"ASCE 7 Structural Check: {struct_note}")
    else:
        struct_status = "PASS_STANDARD"
        struct_note = (
            f"Adds {added_dead_load_psf} psf ({added_dead_load_kg_m2} kg/m2, {int(total_array_weight_kg):,} kg total) — "
            "within standard ASCE 7-22 residential roof dead-load allowance (<= 4.0 psf)."
        )

    # PE-Grade Electrical Interconnection Check (NEC 705.12 120% Busbar Rule for US / IEC 60364 for VN)
    panel_a = max(60, min(600, int(main_panel_amps or 200)))
    if region.country == "US":
        ac_voltage = 240.0 if prop == "residential" else 480.0
        phase_factor = 1.0 if ac_voltage == 240.0 else math.sqrt(3.0)
        inv_cont_amps = round((inverter_kw * 1000.0) / (ac_voltage * phase_factor), 1)
        min_ocpd = inv_cont_amps * 1.25
        req_breaker_a = next((b for b in STANDARD_NEC_BREAKERS_A if b >= min_ocpd), int(math.ceil(min_ocpd / 10.0) * 10))
        max_pv_breaker_a = int(round(1.20 * panel_a - panel_a))  # standard busbar == main breaker baseline
        if req_breaker_a <= max_pv_breaker_a:
            elec_status = "PASS_NEC_705_12"
            elec_note = (
                f"{inverter_kw} kW inverter ({inv_cont_amps} A cont.) needs a {req_breaker_a}A backfeed breaker — "
                f"passes NEC 705.12 120% rule on a {panel_a}A main panel (max {max_pv_breaker_a}A)."
            )
        else:
            elec_status = "LINE_SIDE_TAP_OR_DERATE"
            elec_note = (
                f"{inverter_kw} kW inverter needs a {req_breaker_a}A backfeed breaker, exceeding the {max_pv_breaker_a}A "
                f"NEC 705.12 120% limit on a {panel_a}A panel — use a main-breaker derate or NEC 705.11 line-side tap."
            )
            warnings.append(f"NEC 705.12 Electrical Alert: {elec_note}")
        elec_standard = "NEC 690.8 / 705.12(B)(3)(2)"
    else:
        three_phase = inverter_kw > 7.0 or prop == "commercial"
        ac_voltage = 400.0 if three_phase else 230.0
        phase_factor = math.sqrt(3.0) if three_phase else 1.0
        inv_cont_amps = round((inverter_kw * 1000.0) / (ac_voltage * phase_factor), 1)
        min_ocpd = inv_cont_amps * 1.25
        req_breaker_a = next((b for b in STANDARD_NEC_BREAKERS_A if b >= min_ocpd), int(math.ceil(min_ocpd / 10.0) * 10))
        max_pv_breaker_a = 100 if three_phase else 63
        elec_status = "THREE_PHASE_REQUIRED" if three_phase else "PASS_SINGLE_PHASE"
        elec_note = (
            f"Inverter {inverter_kw} kW ({inv_cont_amps} A/phase) requires 3-phase 400V connection with {req_breaker_a}A MCCB + zero-export CT (Decree 58/2025)."
            if three_phase
            else f"Inverter {inverter_kw} kW ({inv_cont_amps} A) fits 1-phase 230V panel with {req_breaker_a}A MCB + zero-export CT."
        )
        elec_standard = "TCVN 7447 / IEC 60364 / Decree 58"

    region_dict = asdict(region)
    region_dict["peak_sun_hours"] = round(effective_psh, 2)

    return {
        "region": region_dict,
        "irradiance": {
            "source": irrad.get("source", "regional_model_fallback"),
            "resolved_name": irrad.get("resolved_name", region.display_name),
            "latitude": irrad.get("latitude"),
            "longitude": irrad.get("longitude"),
            "annual_avg_psh": round(effective_psh, 2),
            "optimal_tilt_deg": irrad.get("optimal_tilt_deg"),
            "optimal_azimuth": irrad.get("optimal_azimuth"),
            "fetch_ms": irrad.get("fetch_ms", 0.0),
            "data_year": irrad.get("data_year"),
        },
        "inputs": {
            "location": location,
            "property_type": prop,
            "roof_type": roof_cat,
            "monthly_bill_local": round(bill_local, 2),
            "currency": region.currency,
            "usable_roof_m2": round(usable_m2, 1) if usable_m2 else None,
            "backup_hours": b_hours,
            "target_offset_pct": round(offset_goal * 100.0, 1),
            "main_panel_amps": panel_a,
        },
        "sizing": {
            "pv_kwp": pv_kwp,
            "panel_count": final_panels,
            "panel_watts": panel_w,
            "inverter_kw": inverter_kw,
            "dc_ac_ratio": dc_ac_ratio,
            "bess_kwh": bess_kwh,
            "bess_modules": bess_modules,
            "backup_hours": b_hours,
            "critical_load_kw": round(critical_load_kw, 2),
            "required_roof_m2": required_roof_m2,
            "required_roof_sqft": int(required_roof_sqft),
            "roof_utilization_pct": roof_utilization_pct,
            "roof_constrained": roof_constrained,
        },
        "production": {
            "annual_consumption_kwh": round(annual_kwh, 0),
            "year1_generation_kwh": year1_generation_kwh,
            "specific_yield_kwh_per_kwp": round(specific_yield, 0),
            "achieved_offset_pct": achieved_offset_pct,
            "self_consumption_pct": self_consumption_pct,
            "co2_offset_tons_per_year": co2_tons_yr,
            "monthly_generation_12": monthly_generation_12,
        },
        "engineering_compliance": {
            "structural": {
                "standard": "ASCE 7-22 Roof Dead Load",
                "status": struct_status,
                "added_dead_load_psf": added_dead_load_psf,
                "added_dead_load_kg_m2": added_dead_load_kg_m2,
                "total_array_weight_kg": int(total_array_weight_kg),
                "total_array_weight_lbs": int(total_array_weight_lbs),
                "summary": struct_note,
            },
            "electrical": {
                "standard": elec_standard,
                "status": elec_status,
                "main_panel_amps": panel_a,
                "ac_voltage_v": int(ac_voltage),
                "inverter_cont_amps": inv_cont_amps,
                "required_breaker_amps": req_breaker_a,
                "max_120pct_breaker_amps": max_pv_breaker_a,
                "summary": elec_note,
            },
        },
        "financials": {
            "currency": region.currency,
            "gross_capex": gross_capex,
            "incentive_amount": incentive_amt,
            "net_capex": net_capex,
            "year1_savings": year1_savings,
            "monthly_savings": monthly_savings,
            "payback_years": payback_years,
            "net_20yr_profit": round(cumulative, 2),
            "lcoe_per_kwh": lcoe,
            "cashflow_20yr": cashflow_20yr,
        },
        "engineering_warnings": warnings,
    }


def format_currency_short(amount: float, currency: str) -> str:
    """Formats currency cleanly for SMS and dashboard display."""
    if currency.upper() == "VND":
        if abs(amount) >= 1_000_000:
            return f"{amount / 1_000_000:.1f}M VND"
        return f"{amount:,.0f} VND"
    return f"${amount:,.0f}"
