"""Shared settings for the whole project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

TIMEZONE = "Asia/Dhaka"

# City name -> (latitude, longitude)
CITIES = {
    "Dhaka": (23.8103, 90.4125),
    "Chattogram": (22.3569, 91.7832),
    "Khulna": (22.8456, 89.5403),
    "Rajshahi": (24.3745, 88.6042),
}

# Open-Meteo air quality history starts in August 2022.
HISTORY_START = "2022-08-04"

TARGET = "pm2_5"
AIR_VARS = ["pm2_5", "pm10", "nitrogen_dioxide", "ozone"]
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
]

MAX_HORIZON = 72          # forecast up to 72 hours ahead
TEST_DAYS = 120           # the most recent days are held out for testing
ORIGIN_STEP_HOURS = 5     # test start points are 5 hours apart (covers every clock hour)

# One model per horizon group: (first hour, last hour, gap between training start points).
# Short horizons behave differently from long ones, and get more training start points.
HORIZON_GROUPS = [(1, 3, 1), (4, 12, 2), (13, 72, 5)]

# US EPA PM2.5 breakpoints (2024 update), in ug/m3: (upper limit, label, colour)
PM25_CATEGORIES = [
    (9.0, "Good", "#2e9e4f"),
    (35.4, "Moderate", "#d6b400"),
    (55.4, "Unhealthy for sensitive groups", "#e8871e"),
    (125.4, "Unhealthy", "#d13b3b"),
    (225.4, "Very unhealthy", "#8e44ad"),
    (float("inf"), "Hazardous", "#6e1423"),
]


def pm25_category(value: float) -> tuple[str, str]:
    """Return (label, colour) for a PM2.5 value."""
    for limit, label, colour in PM25_CATEGORIES:
        if value <= limit:
            return label, colour
    return PM25_CATEGORIES[-1][1], PM25_CATEGORIES[-1][2]
