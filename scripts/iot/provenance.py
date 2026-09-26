"""Dataset origin checks shared by training and evaluation."""


def verified_source(sample: dict, source_file: str) -> str:
    """Never infer hardware origin from a room code or an untrusted REAL label."""
    generated = "simulationSeed" in sample or "scenarioId" in sample
    if source_file == "synthetic_normal.json":
        if not isinstance(sample.get("reading"), dict):
            raise ValueError("Synthetic sample is missing its reading object")
        return "SIMULATED"
    if (generated or sample.get("dataSource") != "REAL"
            or sample.get("deviceId") != "ESP32_IOT_01"
            or sample.get("room_code") != "A101"
            or not isinstance(sample.get("reading"), dict)):
        raise ValueError("real_normal.json contains unverified or synthetic records; re-export from A101 MongoDB")
    return "REAL"
