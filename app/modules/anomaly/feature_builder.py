"""Unified feature builder for IoT anomaly detection.

Shared identically between offline training and online serving to eliminate
training-serving skew.
"""

import math
from typing import Any
import numpy as np

from app.modules.anomaly.schemas import ReadingPayload, HistoryItem, MasterContext

ELECTRICITY_FEATURE_NAMES = [
    "consumptionKwh", "peakPowerW", "avgPowerW", "minVoltageV", "maxCurrentA",
    "rolling1h", "rolling24h", "rolling168h", "sameHourPreviousWeek",
    "kwhPerOccupant", "powerCrestFactor", "hourSin", "hourCos", "daySin", "dayCos",
    "isWeekend", "occupantsCount",
]
WATER_FEATURE_NAMES = [
    "consumptionLiters", "avgFlowRateLpm", "peakFlowRateLpm", "activeMinutes",
    "rolling1h", "rolling24h", "rolling168h", "sameHourPreviousWeek",
    "litersPerOccupant", "consecutiveActiveHours", "hourSin", "hourCos", "daySin",
    "dayCos", "isWeekend", "occupantsCount",
]


def compute_cyclic_time(hour: int, day_of_week: int) -> tuple[float, float, float, float]:
    """Computes sine and cosine cyclic transformations for hour (0-23) and day (1-7)."""
    hour_rad = 2.0 * math.pi * hour / 24.0
    hour_sin = math.sin(hour_rad)
    hour_cos = math.cos(hour_rad)

    day_rad = 2.0 * math.pi * (day_of_week - 1) / 7.0
    day_sin = math.sin(day_rad)
    day_cos = math.cos(day_rad)

    return hour_sin, hour_cos, day_sin, day_cos


def build_feature_vectors(
    reading: ReadingPayload,
    history: list[HistoryItem],
    master_context: MasterContext,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Builds electricity and water feature vectors and computes analytical statistics for XAI."""
    occupants = max(1, master_context.occupantsCount)
    hour = reading.hourOfDay
    day = reading.dayOfWeek
    h_sin, h_cos, d_sin, d_cos = compute_cyclic_time(hour, day)
    weekend = 1.0 if reading.isWeekend else 0.0

    # Extract historical electricity and water time series (ordered from most recent to oldest)
    elec_kwh_hist = [h.consumptionKwh for h in history]
    water_l_hist = [h.consumptionLiters for h in history]
    water_flow_hist = [h.avgFlowRateLpm for h in history]

    # Calculate rolling statistics
    elec_1h = elec_kwh_hist[0] if len(elec_kwh_hist) >= 1 else reading.consumptionKwh
    elec_24h = float(np.mean(elec_kwh_hist[:24])) if elec_kwh_hist else reading.consumptionKwh
    elec_7d = float(np.mean(elec_kwh_hist[:168])) if elec_kwh_hist else elec_24h

    water_1h = water_l_hist[0] if len(water_l_hist) >= 1 else reading.consumptionLiters
    water_24h = float(np.mean(water_l_hist[:24])) if water_l_hist else reading.consumptionLiters
    water_7d = float(np.mean(water_l_hist[:168])) if water_l_hist else water_24h

    # Same hour previous week (index ~ 167 in 1-hour resolution)
    same_hour_prev_week_elec = elec_kwh_hist[167] if len(elec_kwh_hist) >= 168 else elec_7d
    same_hour_prev_week_water = water_l_hist[167] if len(water_l_hist) >= 168 else water_7d

    # Consecutive active water windows (hours)
    consecutive_water_active = 0
    if reading.activeMinutes > 0 or reading.avgFlowRateLpm > 0.05:
        consecutive_water_active = 1
        for flow in water_flow_hist:
            if flow > 0.05:
                consecutive_water_active += 1
            else:
                break

    # Per-occupant normalization
    elec_per_occupant = reading.consumptionKwh / occupants
    water_per_occupant = reading.consumptionLiters / occupants

    # Power ratio
    power_crest_factor = reading.peakPowerW / (reading.avgPowerW + 1e-3)

    # Electricity feature vector
    # [consumptionKwh, peakPowerW, avgPowerW, minVoltageV, maxCurrentA,
    #  elec_1h, elec_24h, elec_7d, same_hour_prev_week_elec, elec_per_occupant,
    #  power_crest_factor, h_sin, h_cos, d_sin, d_cos, weekend, occupants]
    elec_features = np.array(
        [
            reading.consumptionKwh,
            reading.peakPowerW,
            reading.avgPowerW,
            reading.minVoltageV,
            reading.maxCurrentA,
            elec_1h,
            elec_24h,
            elec_7d,
            same_hour_prev_week_elec,
            elec_per_occupant,
            power_crest_factor,
            h_sin,
            h_cos,
            d_sin,
            d_cos,
            weekend,
            float(occupants),
        ],
        dtype=np.float32,
    )

    # Water feature vector
    # [consumptionLiters, avgFlowRateLpm, peakFlowRateLpm, activeMinutes,
    #  water_1h, water_24h, water_7d, same_hour_prev_week_water, water_per_occupant,
    #  consecutive_water_active, h_sin, h_cos, d_sin, d_cos, weekend, occupants]
    water_features = np.array(
        [
            reading.consumptionLiters,
            reading.avgFlowRateLpm,
            reading.peakFlowRateLpm,
            float(reading.activeMinutes),
            water_1h,
            water_24h,
            water_7d,
            same_hour_prev_week_water,
            water_per_occupant,
            float(consecutive_water_active),
            h_sin,
            h_cos,
            d_sin,
            d_cos,
            weekend,
            float(occupants),
        ],
        dtype=np.float32,
    )

    stats = {
        "elec_consumption": reading.consumptionKwh,
        "elec_24h_mean": round(elec_24h, 3),
        "elec_7d_mean": round(elec_7d, 3),
        "elec_ratio_24h": round(reading.consumptionKwh / (elec_24h + 1e-4), 2),
        "water_consumption": reading.consumptionLiters,
        "water_24h_mean": round(water_24h, 1),
        "water_7d_mean": round(water_7d, 1),
        "water_ratio_24h": round(reading.consumptionLiters / (water_24h + 1e-4), 2),
        "consecutive_water_hours": consecutive_water_active,
        "occupants": occupants,
    }

    return elec_features, water_features, stats
