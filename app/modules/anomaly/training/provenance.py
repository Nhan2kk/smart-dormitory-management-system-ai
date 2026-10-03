"""Dataset origin checks shared by training and evaluation."""

from typing import Any


def verified_source(sample: dict[str, Any], source_file: str) -> str:
    """Never infer hardware origin from a room code or an untrusted REAL label."""
    if not isinstance(sample.get("reading"), dict) or not isinstance(
        sample.get("occupantsCount"), int
    ):
        raise ValueError(
            f"{source_file} contains records without reading/occupantsCount; re-export from MongoDB"
        )
    generated = "simulationSeed" in sample or "scenarioId" in sample
    if source_file.startswith("synthetic_"):
        if not generated or sample.get("dataSource") != "SIMULATED":
            raise ValueError(f"{source_file} contains records that are not labelled as simulated")
        return "SIMULATED"
    device_id = sample.get("deviceId")
    room_code = sample.get("room_code")
    if (
        generated
        or sample.get("dataSource") != "REAL"
        or not isinstance(device_id, str)
        or not device_id.strip()
        or device_id.upper().startswith("SIM_")
        or not isinstance(room_code, str)
        or not room_code.strip()
    ):
        raise ValueError(
            f"{source_file} contains unverified or synthetic records; re-export from MongoDB"
        )
    return "REAL"
