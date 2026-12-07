from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    cutoff: str = "2022-01-01"
    seed: int = 17
    top_k: tuple[int, ...] = (5, 10, 20)
    artifact_dir: Path = Path("artifacts/latest")
    data_dir: Path = Path("data")
    max_features: int = 250_000
    max_neighbors: int = 100
