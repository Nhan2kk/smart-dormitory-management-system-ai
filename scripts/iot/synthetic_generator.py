"""Physics-Informed Synthetic Telemetry Generator for Smart Dormitory IoT.

Implements Section 9.4 and requirements of IOT_AI_RISK_MODEL_PLAN.md:
- Generates 6 months (180 days) synthetic baseline using the A101 hardware profile
- Generates 14 days baseline normal data for the remaining rooms
- Reproducible random seed (42), scenarioId, profileVersion, simulationSeed
- Generates realistic anomalies ONLY for validation, testing, and evaluation
"""

import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data" / "iot"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Fixed seed for deterministic reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

PROFILE_VERSION = "1.0.0"
SCENARIO_ID_BASELINE = "BASELINE_6M_A101"

ROOMS = [
    {"room_code": "A101", "occupants": 4, "type": "STANDARD", "days": 180}, # Synthetic data using A101 profile
    {"room_code": "A102", "occupants": 4, "type": "STANDARD", "days": 14},
    {"room_code": "A103", "occupants": 2, "type": "SERVICE", "days": 14},
    {"room_code": "A104", "occupants": 6, "type": "STANDARD", "days": 14},
    {"room_code": "A201", "occupants": 4, "type": "STANDARD", "days": 14},
    {"room_code": "A202", "occupants": 8, "type": "ECONOMY", "days": 14},
    {"room_code": "B101", "occupants": 4, "type": "STANDARD", "days": 14},
    {"room_code": "B102", "occupants": 4, "type": "STANDARD", "days": 14},
    {"room_code": "B201", "occupants": 2, "type": "SERVICE", "days": 14},
    {"room_code": "B202", "occupants": 6, "type": "STANDARD", "days": 14},
]


def generate_hourly_normal(
    room_code: str,
    occupants: int,
    timestamp: datetime,
) -> dict:
    """Simulates realistic normal electricity and water consumption based on time and occupants."""
    hour = timestamp.hour
    weekday = timestamp.weekday()  # 0=Monday, 6=Sunday
    is_weekend = weekday >= 5

    # 1. Electricity physics profile
    # Base load (Wi-Fi router, fridge, chargers)
    base_power = random.uniform(35.0, 70.0)

    # Activity profile
    if 0 <= hour < 6:
        # Deep sleep
        active_ratio = 0.05
        ac_power = random.choice([0.0, 150.0, 250.0]) if hour > 1 else 100.0
        avg_power = base_power + (occupants * 15.0) + ac_power
        peak_power = avg_power + random.uniform(10.0, 40.0)
    elif 6 <= hour < 8:
        # Morning waking up, showers, lights
        active_ratio = 0.8
        appliances = random.uniform(100.0, 400.0)
        avg_power = base_power + (occupants * 60.0) + appliances
        peak_power = avg_power + random.uniform(100.0, 500.0)
    elif 8 <= hour < 17:
        # Day time: lectures or studying
        active_ratio = 0.4 if is_weekend else 0.15
        study_power = (occupants * active_ratio) * random.uniform(60.0, 120.0)
        avg_power = base_power + study_power
        peak_power = avg_power + random.uniform(50.0, 150.0)
    elif 17 <= hour < 22:
        # Evening peak: cooking, computers, lighting, entertainment
        active_ratio = 0.95
        dinner_cooking = random.choice([0.0, 600.0, 1200.0])  # Induction cooker / microwave occasional
        avg_power = base_power + (occupants * 120.0) + (dinner_cooking * 0.3)
        peak_power = avg_power + dinner_cooking + random.uniform(100.0, 300.0)
    else:
        # 22 - 24: wind-down, gaming, studying
        active_ratio = 0.6
        avg_power = base_power + (occupants * 70.0)
        peak_power = avg_power + random.uniform(30.0, 120.0)

    consumption_kwh = round((avg_power * 1.0) / 1000.0, 3)
    voltage = round(random.gauss(221.0, 2.5), 1)
    voltage = max(205.0, min(235.0, voltage))
    current_a = round(avg_power / voltage, 2)

    # 2. Water physics profile
    if 0 <= hour < 6:
        # Sleep: occasional toilet flush (0-6 Liters)
        liters = random.choices([0.0, 4.5, 6.0], weights=[0.85, 0.10, 0.05])[0]
        active_secs = 60 if liters > 0 else 0
        peak_flow = 6.0 if liters > 0 else 0.0
    elif 6 <= hour < 8:
        # Morning routine: shower, brushing teeth
        liters = round(occupants * random.uniform(15.0, 35.0), 1)
        active_secs = min(3600, int(liters * 12))
        peak_flow = round(random.uniform(7.0, 10.5), 1)
    elif 8 <= hour < 17:
        # Daytime: light usage
        liters = round(occupants * (0.5 if not is_weekend else 3.0) * random.uniform(2.0, 8.0), 1)
        active_secs = min(3600, int(liters * 15))
        peak_flow = round(random.uniform(4.0, 7.5), 1) if liters > 0 else 0.0
    elif 17 <= hour < 22:
        # Evening routine: cooking, dishes, evening shower
        liters = round(occupants * random.uniform(20.0, 45.0), 1)
        active_secs = min(3600, int(liters * 12))
        peak_flow = round(random.uniform(8.0, 12.0), 1)
    else:
        # Late night
        liters = round(occupants * random.uniform(3.0, 8.0), 1)
        active_secs = min(3600, int(liters * 15))
        peak_flow = round(random.uniform(5.0, 8.0), 1) if liters > 0 else 0.0

    consumption_m3 = round(liters / 1000.0, 4)
    avg_flow = round((liters / (active_secs / 60.0)), 2) if active_secs > 0 else 0.0

    device_id = "ESP32_IOT_01" if room_code == "A101" else f"ESP32_{room_code}"
    uses_a101_profile = (room_code == "A101")

    return {
        "deviceId": device_id,
        "roomCode": room_code,
        "room_code": room_code,
        # Synthetic data must never be labelled REAL, even when it mimics A101.
        "dataSource": "SIMULATED",
        "timestamp": timestamp.isoformat(),
        "hourKey": timestamp.strftime("%Y-%m-%dT%H"),
        "occupantsCount": occupants,
        "schemaVersion": "1.0.0",
        "simulationSeed": RANDOM_SEED,
        "scenarioId": SCENARIO_ID_BASELINE if uses_a101_profile else "BASELINE_14D_MULTI",
        "profileVersion": PROFILE_VERSION,
        "sensorReadOk": True,
        "reading": {
            "consumptionKwh": consumption_kwh,
            "avgPowerW": round(avg_power, 1),
            "peakPowerW": round(peak_power, 1),
            "avgVoltageV": voltage,
            "minVoltageV": round(voltage - random.uniform(1.0, 4.0), 1),
            "maxCurrentA": round(current_a * 1.25, 2),
            "consumptionM3": consumption_m3,
            "consumptionLiters": liters,
            "activeMinutes": round(active_secs / 60.0, 1),
            "activeSeconds": active_secs,
            "avgFlowRateLpm": avg_flow,
            "peakFlowRateLpm": peak_flow,
        },
        "is_anomaly": False,
        "anomaly_type": None,
    }


def generate_anomalous_samples(count_per_type: int = 40) -> list[dict]:
    """Generates synthetic anomalous samples strictly adhering to the 5 plan scenarios.
    
    Used EXCLUSIVELY for Validation and Testing, NOT for Isolation Forest training.
    """
    anomalies = []
    base_time = datetime(2026, 9, 20, 2, 0, 0, tzinfo=timezone.utc)

    # 1. NIGHT_WATER_LEAK: Continuous small/medium flow 02:00 - 05:00
    for i in range(count_per_type):
        t = base_time + timedelta(hours=i % 4)
        sample = generate_hourly_normal("A101", 4, t)
        sample["is_anomaly"] = True
        sample["anomaly_type"] = "NIGHT_WATER_LEAK"
        sample["scenarioId"] = "SCENARIO_NIGHT_WATER_LEAK"
        leak_liters = round(random.uniform(45.0, 180.0), 1)
        sample["reading"]["consumptionLiters"] = leak_liters
        sample["reading"]["consumptionM3"] = round(leak_liters / 1000.0, 4)
        sample["reading"]["activeMinutes"] = random.randint(48, 60)
        sample["reading"]["activeSeconds"] = sample["reading"]["activeMinutes"] * 60
        sample["reading"]["avgFlowRateLpm"] = round(leak_liters / sample["reading"]["activeMinutes"], 2)
        sample["reading"]["peakFlowRateLpm"] = round(sample["reading"]["avgFlowRateLpm"] * 1.3, 2)
        anomalies.append(sample)

    # 2. POWER_OVERLOAD: Power >= 2200W (Induction cooker + Kettle + Iron together)
    for i in range(count_per_type):
        t = base_time + timedelta(hours=i * 2 + 10)
        sample = generate_hourly_normal("A102", 4, t)
        sample["is_anomaly"] = True
        sample["anomaly_type"] = "POWER_OVERLOAD"
        sample["scenarioId"] = "SCENARIO_POWER_OVERLOAD"
        peak_w = round(random.uniform(2300.0, 3600.0), 1)
        sample["reading"]["peakPowerW"] = peak_w
        sample["reading"]["avgPowerW"] = round(peak_w * 0.75, 1)
        sample["reading"]["consumptionKwh"] = round((sample["reading"]["avgPowerW"] * 1.0) / 1000.0, 3)
        sample["reading"]["maxCurrentA"] = round(peak_w / 220.0, 2)
        anomalies.append(sample)

    # 3. VOLTAGE_DROP: Grid brownout < 190V
    for i in range(count_per_type):
        t = base_time + timedelta(hours=i * 3 + 1)
        sample = generate_hourly_normal("A104", 6, t)
        sample["is_anomaly"] = True
        sample["anomaly_type"] = "VOLTAGE_DROP"
        sample["scenarioId"] = "SCENARIO_VOLTAGE_DROP"
        v_min = round(random.uniform(160.0, 188.0), 1)
        sample["reading"]["minVoltageV"] = v_min
        sample["reading"]["avgVoltageV"] = round(v_min + random.uniform(1.0, 5.0), 1)
        anomalies.append(sample)

    # 4. WATER_ABNORMAL_HIGH: Pipe rupture or left open tap
    for i in range(count_per_type):
        t = base_time + timedelta(hours=i * 2 + 8)
        sample = generate_hourly_normal("A101", 4, t)
        sample["is_anomaly"] = True
        sample["anomaly_type"] = "WATER_ABNORMAL_HIGH"
        sample["scenarioId"] = "SCENARIO_WATER_BURST"
        flow_peak = round(random.uniform(14.0, 22.0), 1)
        liters = round(random.uniform(350.0, 850.0), 1)
        sample["reading"]["peakFlowRateLpm"] = flow_peak
        sample["reading"]["avgFlowRateLpm"] = round(flow_peak * 0.7, 1)
        sample["reading"]["consumptionLiters"] = liters
        sample["reading"]["consumptionM3"] = round(liters / 1000.0, 4)
        sample["reading"]["activeMinutes"] = random.randint(35, 60)
        sample["reading"]["activeSeconds"] = sample["reading"]["activeMinutes"] * 60
        anomalies.append(sample)

    # 5. ELECTRICITY_ABNORMAL_HIGH: High prolonged consumption
    for i in range(count_per_type):
        t = base_time + timedelta(hours=i * 2 + 13)
        sample = generate_hourly_normal("A201", 4, t)
        sample["is_anomaly"] = True
        sample["anomaly_type"] = "ELECTRICITY_ABNORMAL_HIGH"
        sample["scenarioId"] = "SCENARIO_ELECTRICITY_ABNORMAL_HIGH"
        kwh = round(random.uniform(1.8, 3.2), 3)
        sample["reading"]["consumptionKwh"] = kwh
        sample["reading"]["avgPowerW"] = round(kwh * 1000.0, 1)
        sample["reading"]["peakPowerW"] = round(kwh * 1000.0 * 1.3, 1)
        anomalies.append(sample)

    return anomalies


def generate_all():
    print("Generating synthetic datasets following IOT_AI_RISK_MODEL_PLAN...")
    print(f"Random seed fixed: {RANDOM_SEED}")

    # 1. Normal Dataset
    start_time = datetime(2026, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    normal_samples = []

    for room in ROOMS:
        total_hours = room["days"] * 24
        print(f"Generating {room['days']} days ({total_hours} hours) for room {room['room_code']}...")
        for hour_offset in range(total_hours):
            t = start_time + timedelta(hours=hour_offset)
            normal_samples.append(
                generate_hourly_normal(room["room_code"], room["occupants"], t)
            )

    normal_path = DATA_DIR / "synthetic_normal.json"
    with open(normal_path, "w", encoding="utf-8") as f:
        json.dump(normal_samples, f, ensure_ascii=False, indent=2)

    print(f"-> Generated {len(normal_samples)} normal samples in: {normal_path}")

    # 2. Anomalies Dataset: strictly for validation and testing
    anomaly_samples = generate_anomalous_samples(count_per_type=50)
    anomalies_path = DATA_DIR / "synthetic_anomalies.json"
    with open(anomalies_path, "w", encoding="utf-8") as f:
        json.dump(anomaly_samples, f, ensure_ascii=False, indent=2)

    print(f"-> Generated {len(anomaly_samples)} anomaly samples in: {anomalies_path}")
    print("Data generation complete and strictly adhering to Plan Section 9.4!")


if __name__ == "__main__":
    generate_all()
