
import json
from pathlib import Path

source = Path(
    "configs/pressure_superposition/"
    "larry_network_001/configuration.json"
)

out = Path("configs/pressure_superposition/experiments")
out.mkdir(parents=True, exist_ok=True)

base = json.loads(source.read_text(encoding="utf-8"))


def write(name, fine, coarse, pressures):
    cfg = json.loads(json.dumps(base))
    cfg["description"] = (
        f"Controlled synthetic pressure recovery: {name}. "
        "Fixed Larry benchmark geometry and elastic properties."
    )
    cfg["fine_splits"] = fine
    cfg["coarse_splits"] = coarse
    cfg["true_coefficients_pa"] = pressures
    cfg["verification_pressure_pa"] = 1_000_000.0

    path = out / f"{name}.json"
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("Created:", path)


write(
    "single_cuboid",
    [1, 1, 1],
    [1, 1, 1],
    [1_000_000.0],
)

write(
    "uniform_four_zone",
    [2, 2, 1],
    [2, 2, 1],
    [1_000_000.0] * 4,
)

write(
    "uniform_nine_zone",
    [3, 3, 1],
    [3, 3, 1],
    [1_000_000.0] * 9,
)
