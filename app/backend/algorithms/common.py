from dataclasses import dataclass


@dataclass(frozen=True)
class AlgorithmConfig:
    backend_dir: str
    checkpoint_path_1: str
    checkpoint_path_2: str | None
    sample_rate: int = 100
    wrist_resample_rate: int = 50
    thigh_resample_rate: int = 20
    winsec: int = 30
    n_jobs: int = 4
    device: str | None = None


@dataclass(frozen=True)
class AlgorithmContext:
    data_dir: str
    mid_dir: str
    output_root: str
    config: AlgorithmConfig


def sensor_key(sensor_location):
    sensor = str(sensor_location or "Wrist").strip().lower()
    if sensor in {"wrist", "hand"}:
        return "wrist"
    if sensor in {"thigh", "leg"}:
        return "thigh"
    raise ValueError(f"Unsupported sensor location: {sensor_location}")
