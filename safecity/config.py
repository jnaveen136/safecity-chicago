"""Constants shared by the pipeline and the API (single source of truth)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("SAFECITY_DATA", ROOT / "Data"))
ARTIFACTS = ROOT / "artifacts"          # small generated outputs that are committed

# Chicago bounding box and the risk grid (0.005 deg ~ 555 m N-S x 415 m E-W)
LAT_MIN, LAT_MAX = 41.64, 42.03
LON_MIN, LON_MAX = -87.94, -87.52
GRID = 0.005

# Crime taxonomy: Chicago `primary_type` -> category, and category severity (0..1)
CATEGORY = {
    "ASSAULT": "violent", "BATTERY": "violent", "HOMICIDE": "violent", "HUMAN TRAFFICKING": "violent",
    "INTIMIDATION": "violent", "KIDNAPPING": "violent", "OFFENSE INVOLVING CHILDREN": "violent",
    "ROBBERY": "violent", "STALKING": "violent",
    "CRIMINAL SEXUAL ASSAULT": "sexual", "OBSCENITY": "sexual", "PROSTITUTION": "sexual",
    "PUBLIC INDECENCY": "sexual", "SEX OFFENSE": "sexual",
    "WEAPONS VIOLATION": "weapons", "CONCEALED CARRY LICENSE VIOLATION": "weapons",
    "ARSON": "property", "BURGLARY": "property", "CRIMINAL DAMAGE": "property",
    "MOTOR VEHICLE THEFT": "property", "THEFT": "property",
    "NARCOTICS": "drugs", "OTHER NARCOTIC VIOLATION": "drugs",
}  # everything else -> "other"
SEVERITY = {"violent": 1.0, "sexual": 1.0, "weapons": 0.8, "property": 0.4, "drugs": 0.3, "other": 0.1}
CATEGORIES = ["violent", "sexual", "weapons", "property", "drugs", "other"]
DEFAULT_USER_WEIGHTS = {"violent": 10, "sexual": 8, "weapons": 7, "property": 5, "drugs": 3, "other": 1}

# How much a crime at this kind of place matters to someone walking past.
# Street/sidewalk crimes count fully; crimes inside homes barely affect a pedestrian.
LOCATION_WEIGHT = {
    "STREET": 1.0, "SIDEWALK": 1.0, "ALLEY": 0.9, "CTA TRAIN": 0.8,
    "PARKING LOT / GARAGE (NON RESIDENTIAL)": 0.8, "BAR OR TAVERN": 0.7, "GAS STATION": 0.7,
    "PARK PROPERTY": 0.7, "SCHOOL - PUBLIC GROUNDS": 0.7, "CONVENIENCE STORE": 0.6,
    "SMALL RETAIL STORE": 0.6, "SCHOOL - PUBLIC BUILDING": 0.6, "VEHICLE NON-COMMERCIAL": 0.6,
    "COMMERCIAL / BUSINESS OFFICE": 0.4, "HOSPITAL BUILDING / GROUNDS": 0.4,
    "RESIDENCE - PORCH / HALLWAY": 0.4, "RESIDENCE - YARD (FRONT / BACK)": 0.3,
    "APARTMENT": 0.2, "RESIDENCE": 0.2, "RESIDENCE - GARAGE": 0.2,
}
DEFAULT_LOCATION_WEIGHT = 0.5

NIGHT_HOURS = {22, 23, 0, 1, 2, 3, 4, 5}
RUSH_HOURS = {7, 8, 9, 16, 17, 18}


def lat_grid(lat):
    return ((lat - LAT_MIN) / GRID).astype(int)


def lon_grid(lon):
    return ((lon - LON_MIN) / GRID).astype(int)
