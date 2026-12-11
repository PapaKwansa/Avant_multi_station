"""Deterministic exterior checks for the user-supplied cuboid strain kernel.

Illustrative inputs only: not an AVANT field run, COMSOL comparison, or complete
verification of poroelasticity. No analytical expression is changed. The caller
selects a mechanics module containing disp(), strain(), linear_trans(), and
charac_strain(). Only NumPy and Python's standard library are required.

Example:
    python run_kernel_consistency_checks.py --module multi_station_strain.py
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
from itertools import product
import json
from pathlib import Path
import platform
import warnings

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, default=Path(__file__).with_name("multi_station_strain.py"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("kernel_consistency_report.json"))
    args = parser.parse_args()
    source = args.module.resolve()
    spec = importlib.util.spec_from_file_location("supplied_mechanics", source)
    mechanics = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mechanics)
    warnings.simplefilter("always")  # Keep intermediate warnings visible.

    material = dict(E_pa=2.0e9, nu=0.25, alpha=0.8, pressure_change_pa=1.0e6)
    geometry = dict(a=120.0, b=240.0, c=5.0, h=520.0)
    ec = mechanics.charac_strain(mechanics.linear_trans(material["alpha"], material["nu"],
                                                     material["pressure_change_pa"], material["E_pa"]),
                              material["nu"])
    base = {**geometry, "ec": ec, "nu": material["nu"]}
    receivers = {
        "surface_above": (83.0, -71.0, 0.0),
        "shallow_above": (83.0, -71.0, 30.0),
        "lateral_at_reservoir_depth": (367.0, 89.0, 517.0),
        "outside_near_corner": (-126.3, 247.8, 531.2),
    }
    splits = ((1, 1, 1), (2, 2, 1), (4, 4, 1), (8, 8, 1), (4, 4, 2), (4, 4, 4))
    fd_steps_m = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003)
    tolerances = dict(tiling_relative_frobenius=1e-8,
                      best_fd_relative_frobenius=2e-6,
                      surface_traction_relative_to_local_stress=1e-10)

    def strain_at(xyz, kwargs):
        value = np.asarray(mechanics.strain(*xyz, **kwargs), dtype=float)
        if value.shape != (3, 3) or not np.isfinite(value).all():
            raise RuntimeError(f"Nonfinite or invalid strain at {xyz}")
        return value

    def displacement_at(xyz):
        value = np.asarray(mechanics.disp(*xyz, **base), dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise RuntimeError(f"Nonfinite or invalid displacement at {xyz}")
        return value

    tiling_results, fd_results = [], []
    for name, xyz_tuple in receivers.items():
        xyz = np.asarray(xyz_tuple, dtype=float)
        # Explicitly check the receiver is exterior to the parent source.
        if (abs(xyz[0]) <= geometry["a"] and abs(xyz[1]) <= geometry["b"]
                and abs(xyz[2] - geometry["h"]) <= geometry["c"]):
            raise RuntimeError("This check suite is exterior-only")
        reference = strain_at(xyz, base)
        norm = float(np.linalg.norm(reference))
        for nx, ny, nz in splits:
            a, b, c = geometry["a"] / nx, geometry["b"] / ny, geometry["c"] / nz
            tiled = np.zeros((3, 3))
            for ix, iy, iz in product(range(nx), range(ny), range(nz)):
                cx = -geometry["a"] + (2 * ix + 1) * a
                cy = -geometry["b"] + (2 * iy + 1) * b
                cz = -geometry["c"] + (2 * iz + 1) * c
                # Receiver depth retains the original free-surface reference.
                tiled += strain_at((xyz[0] - cx, xyz[1] - cy, xyz[2]),
                                   dict(a=a, b=b, c=c, h=geometry["h"] + cz, ec=ec, nu=material["nu"]))
            # Each finite-cuboid response includes its source volume already.
            difference = tiled - reference
            rel = float(np.linalg.norm(difference) / norm)
            tiling_results.append(dict(receiver=name, splits=[nx, ny, nz],
                                       reference_frobenius_strain=norm,
                                       absolute_frobenius_strain=float(np.linalg.norm(difference)),
                                       max_absolute_component_nanostrain=float(np.max(np.abs(difference)) * 1e9),
                                       relative_frobenius=rel,
                                       passed=rel <= tolerances["tiling_relative_frobenius"]))
        receiver_fd = []
        for step in fd_steps_m:
            jacobian = np.empty((3, 3))
            for axis in range(3):
                shift = np.eye(3)[axis] * step
                if axis == 2 and xyz[2] == 0.0:
                    # Second-order one-sided derivative: do not evaluate above the surface.
                    jacobian[:, axis] = (-3 * displacement_at(xyz) + 4 * displacement_at(xyz + shift)
                                         - displacement_at(xyz + 2 * shift)) / (2 * step)
                else:
                    jacobian[:, axis] = (displacement_at(xyz + shift) - displacement_at(xyz - shift)) / (2 * step)
            fd_strain = 0.5 * (jacobian + jacobian.T)
            difference = fd_strain - reference
            receiver_fd.append(dict(step_m=step, relative_frobenius=float(np.linalg.norm(difference) / norm),
                                    absolute_frobenius_strain=float(np.linalg.norm(difference)),
                                    max_absolute_component_nanostrain=float(np.max(np.abs(difference)) * 1e9)))
        best = min(receiver_fd, key=lambda row: row["relative_frobenius"])
        fd_results.append(dict(receiver=name, reference_frobenius_strain=norm,
                               steps=receiver_fd, best_step_m=best["step_m"],
                               best_relative_frobenius=best["relative_frobenius"],
                               passed=best["relative_frobenius"] <= tolerances["best_fd_relative_frobenius"]))

    shear_modulus = material["E_pa"] / (2 * (1 + material["nu"]))
    lame_lambda = material["E_pa"] * material["nu"] / ((1 + material["nu"]) * (1 - 2 * material["nu"]))
    surface_receivers = ((83.0, -71.0, 0.0), (367.0, 89.0, 0.0), (-222.7, 318.1, 0.0))
    traction_results = []
    for xyz in surface_receivers:
        eps = strain_at(xyz, base)
        # Pressure change is zero in the host at these surface receiver points.
        sigma = 2 * shear_modulus * eps + lame_lambda * np.trace(eps) * np.eye(3)
        traction = sigma @ np.array([0.0, 0.0, -1.0])
        relative = float(np.linalg.norm(traction) / np.linalg.norm(sigma))
        traction_results.append(dict(receiver_m=list(xyz), traction_pa=traction.tolist(),
                                     traction_norm_pa=float(np.linalg.norm(traction)),
                                     local_stress_frobenius_pa=float(np.linalg.norm(sigma)),
                                     relative_to_local_stress=relative,
                                     relative_to_alpha_pressure=float(np.linalg.norm(traction) / (material["alpha"] * material["pressure_change_pa"])),
                                     passed=relative <= tolerances["surface_traction_relative_to_local_stress"]))

    report = dict(
        title="Illustrative exterior consistency checks for the supplied finite-cuboid kernel",
        generated_utc=datetime.now(timezone.utc).isoformat(),
        source_module=str(source), source_sha256=sha256(source.read_bytes()).hexdigest(),
        python=platform.python_version(), numpy=np.__version__,
        scope="Internal mathematical consistency at declared exterior receivers; not independent PDE verification, COMSOL agreement, field validation, interior response, or an active AVANT repository audit.",
        provenance="The selected module is the isolated transcription of the user's pasted expressions, retained unchanged. The original V0 routine is present but unused by these checks.",
        geometry_m=geometry, material=material, receiver_coordinates_m=receivers,
        conventions="Depth is positive downward; source depth h and receiver depth z refer to the original free surface; strain is dimensionless tensor strain; pressure is a perturbation.",
        tolerances=tolerances,
        tolerance_note="Numerical consistency thresholds chosen for these smooth test cases, not field-accuracy or sensor-noise acceptance thresholds. The complete FD step sweep is reported because truncation and cancellation errors compete.",
        uniform_tiling=tiling_results, displacement_gradient=fd_results, free_surface_traction=traction_results,
        summary=dict(max_tiling_relative_frobenius=max(r["relative_frobenius"] for r in tiling_results),
                     worst_receiver_best_fd_relative_frobenius=max(r["best_relative_frobenius"] for r in fd_results),
                     max_surface_traction_pa=max(r["traction_norm_pa"] for r in traction_results),
                     max_surface_traction_relative_to_local_stress=max(r["relative_to_local_stress"] for r in traction_results)),
        all_passed=all(r["passed"] for r in tiling_results + fd_results + traction_results),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "all_passed": report["all_passed"], **report["summary"]}, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
