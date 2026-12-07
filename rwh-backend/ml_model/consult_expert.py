from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import warnings

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "INDIA_HYDROLOGY_FINAL_LABELED.parquet"
MODEL_FILE = BASE_DIR / "hydro_ultimate_rf_model.pkl"

# 20 physical features used by the model (13 climatological + 2 geotechnical + 5 topographic)
FEATURES = [
    "annual_avg_mm",
    "recent_10yr_avg_mm",
    "cv_reliability",
    "avg_max_dry_days",
    "p95_daily_mm",
    "peak_daily_mm",
    "trend_dry_days_per_year",
    "trend_rainy_days_per_year",
    "trend_sdii_intensity",
    "trend_p95_intensity",
    "trend_peak_intensity",
    "design_15min_filter_intensity_mm",
    "design_15min_overflow_intensity_mm",
    "avg_sand_pct",
    "avg_clay_pct",
    "ELEVATION_MEAN",
    "RELIEF_M",
    "RUGGEDNESS_TRI",
    "SLOPE_DEG",
    "CURVATURE",
]

_DF_CACHE = None
_MODEL_BUNDLE_CACHE = None


def load_system():
    """Load the Parquet dataset and the trained model once and keep them in memory."""
    global _DF_CACHE, _MODEL_BUNDLE_CACHE

    if _DF_CACHE is None or _MODEL_BUNDLE_CACHE is None:
        _DF_CACHE = pd.read_parquet(DATA_FILE)
        _MODEL_BUNDLE_CACHE = joblib.load(MODEL_FILE)

    return _DF_CACHE, _MODEL_BUNDLE_CACHE


def get_nearest_grid(target_lat, target_lon, df):
    """Vectorised Euclidean distance to every grid-cell centroid; return the nearest cell."""
    distances = np.sqrt(
        (df["LATITUDE"] - target_lat) ** 2 + (df["LONGITUDE"] - target_lon) ** 2
    )
    nearest_idx = distances.idxmin()
    return df.loc[nearest_idx]


def zone_number(label):
    """'Zone 4: Storage Priority (...)' -> 4"""
    try:
        return int(str(label).split(":")[0].replace("Zone", "").strip())
    except ValueError:
        return 0


def consult_location(target_lat, target_lon, rooftop_area=150.0):
    df, bundle = load_system()

    model = bundle["model"]
    features = bundle.get("features", FEATURES)
    label_map = bundle.get("label_map", {})

    grid = get_nearest_grid(target_lat, target_lon, df)

    # Model input: the 20 physical features of the matched grid cell
    X_input = grid[features].to_frame().T.astype(float)
    predicted_class = model.predict(X_input)[0]
    predicted_label = label_map.get(predicted_class, str(predicted_class))
    zone = zone_number(predicted_label)

    # Real-world variables of the matched cell
    rain = float(grid["recent_10yr_avg_mm"])
    peak_storm = float(grid["peak_daily_mm"])
    dry_days = float(grid["avg_max_dry_days"])
    clay = float(grid["avg_clay_pct"])
    sand = float(grid["avg_sand_pct"])
    slope = float(grid["SLOPE_DEG"])
    rugged = float(grid["RUGGEDNESS_TRI"])
    recharge_type = grid.get("recommended_structure", None)
    if not recharge_type or str(recharge_type) == "None":
        recharge_type = "Recharge Pit"

    # Rooftop harvest estimate: rainfall (mm) x area (m2) x runoff coefficient = litres per year
    runoff_coefficient = 0.85
    harvest_liters = round(rain * float(rooftop_area) * runoff_coefficient, 2)

    # Tank recommendation
    recommended_tank_size = (
        "2000 liters" if rooftop_area < 50 else
        "5000 liters" if rooftop_area < 120 else
        "10000 liters"
    )

    # Engineering interpretation of the predicted zone
    structure = "Custom Assessment Required"
    recharge_feasibility = "Moderate"
    warning = "Standard operational parameters."

    if zone == 1:
        structure = f"Dual System (Filter -> Storage Tank + {recharge_type})"
        recharge_feasibility = "High"
        warning = (
            f"Both harvesting and recharge are suitable. Sand: {sand:.1f}%, "
            f"slope: {slope:.1f} deg. Use overflow from the tank to feed the recharge structure."
        )
    elif zone == 2:
        structure = f"{recharge_type} with Desilting Chamber"
        recharge_feasibility = "High"
        warning = (
            f"Favourable soil and terrain for artificial recharge. Sand: {sand:.1f}%, "
            f"clay: {clay:.1f}%, slope: {slope:.1f} deg."
        )
    elif zone == 3:
        structure = "Storage Tank / Above-Ground Cistern (no recharge pit)"
        recharge_feasibility = "Low"
        warning = (
            f"Impermeable clayey soil (clay {clay:.1f}%). Infiltration is poor: "
            f"store the water, do not recharge."
        )
    elif zone == 4:
        structure = "Storage Tank with Overflow Diversion (artificial recharge unsafe)"
        recharge_feasibility = "Low"
        warning = (
            f"Hilly/rugged terrain (slope {slope:.1f} deg, TRI {rugged:.0f}). "
            f"Recharge structures risk slope instability and flash floods."
        )
    elif zone == 5:
        structure = "Hybrid System (Filter -> Tank -> Soak Pit)"
        recharge_feasibility = "Moderate"
        warning = (
            f"Mixed/moderate potential. Longest dry spell is {dry_days:.0f} days, "
            f"so tank sizing should prioritise long dry periods."
        )

    if peak_storm > 150:
        warning += (
            f" Extreme historical storm ({peak_storm:.0f} mm/day): upsize gutters and "
            f"overflow pipes by 30%."
        )

    return {
        "hydrology_zone": predicted_label,
        "annual_potential": harvest_liters,
        "recommended_tank_size": recommended_tank_size,
        "recharge_feasibility": recharge_feasibility,
        "structure_type": structure,
        "rainfall_estimate": f"{rain:.0f} mm/year",
        "engineering_note": warning,
        "soil_sand_pct": round(sand, 2),
        "soil_clay_pct": round(clay, 2),
        "slope_deg": round(slope, 2),
        "ruggedness_tri": round(rugged, 2),
        "grid_latitude": round(float(grid["LATITUDE"]), 4),
        "grid_longitude": round(float(grid["LONGITUDE"]), 4),
        "max_dry_days": round(dry_days, 2),
        "peak_daily_mm": round(peak_storm, 2),
    }


if __name__ == "__main__":
    try:
        for name, lat, lon in [("Jalandhar", 31.33, 75.58), ("New Delhi", 28.61, 77.21),
                               ("Shimla", 31.10, 77.17), ("Pune", 18.52, 73.86), ("Jaipur", 26.91, 75.79)]:
            r = consult_location(lat, lon, rooftop_area=150)
            print(f"{name:10s} -> {r['hydrology_zone']} | {r['structure_type']} | {r['annual_potential']} L/yr")
    except FileNotFoundError:
        print("Error: Dataset or model file not found in ml_model folder.")
