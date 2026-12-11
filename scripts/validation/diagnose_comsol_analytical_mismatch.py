#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AVANT / COMSOL pointwise mismatch diagnostic.

This diagnostic DOES NOT modify the production analytical model on disk.
It temporarily wraps the production coordinate-transform and tensor-rotation
functions so we can test which stage is responsible for the pointwise
COMSOL-vs-analytical mismatch.

Variants
--------
baseline
    Current production coordinate transform + current production tensor rotation.

coord_identity
    Subtract the fitted center but do NOT rotate station coordinates.
    Useful if the supplied COMSOL x/y coordinates are already aligned with
    the analytical inclusion axes.

coord_reverse_theta
    Current tensor rotation, but use -theta in the coordinate transform.
    Diagnostic only; do not interpret as a production fix.

rotation_identity
    Current coordinate transform, but do NOT rotate the strain tensor back.
    Tests whether the mismatch is introduced primarily by tensor rotation.

rotation_reverse_theta
    Current coordinate transform, but use -theta only for tensor rotation.

both_identity
    No angular rotation in either coordinate transform or tensor rotation;
    center translation remains active.

For each variant, the script optionally optimizes x0_prime and y0_prime,
then reports RMSE, MAE, bias, R2, fitted center, and pointwise residuals.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


# -----------------------------------------------------------------------------
# Repository import
# -----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from avant_model.model.forward_model_multi_station import forward_model_multi_station
from avant_model.model import multi_station_coord_transform
from avant_model.model import multi_station_rotation


# -----------------------------------------------------------------------------
# Fixed COMSOL benchmark used by the current validation dataset
# -----------------------------------------------------------------------------
E = 8.0e9
ALPHA = 0.7
NU = 0.25
H = 520.0
A = 190.0
B = 325.0
C = 2.5
PRESSURE = 1.0e6
THETA_DEG = 15.0
REFERENCE_X0 = 45.0
REFERENCE_Y0 = 170.0

POINT_NAMES = np.array(
    ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"],
    dtype=str,
)

X_POINTS = np.array(
    [250.0, 250.0, -500.0, 20.0, 250.0, -125.0, -125.0, -20.0],
    dtype=float,
)
Y_POINTS = np.array(
    [433.0, -433.0, 0.0, 0.0, 0.0, -217.0, 217.0, 0.0],
    dtype=float,
)
Z_POINTS = np.full(POINT_NAMES.size, 490.0, dtype=float)

OBSERVED = {
    "eXX": np.array(
        [73.63700587446147, 38.177622269176545, -20.711926992788396,
         113.76548439866951, 73.68699639978034, 72.2738128110553,
         83.66388216515473, 110.22035848560935],
        dtype=float,
    ),
    "eYY": np.array(
        [53.693636098227984, -10.78217997852442, 42.129699867226186,
         83.3798702278945, 70.58857207273256, 38.57649604403331,
         79.55613039789043, 83.35785707292456],
        dtype=float,
    ),
    "eZZ": np.array(
        [-43.324471757987354, -8.81509028216544, -6.798327638113172,
         -67.56153293333608, -48.83583100867057, -37.607872661611545,
         -55.43465575856836, -66.29445366251169],
        dtype=float,
    ),
    "eXY": np.array(
        [-23.588311335427274, 25.459857209160585, -11.84176208553133,
         -8.408355567958079, 8.56768518146568, -23.417601686797905,
         1.5589895913234326, -10.868336660671023],
        dtype=float,
    ),
}

COMPONENTS = ("eXX", "eYY", "eZZ", "eXY")


# -----------------------------------------------------------------------------
# Variant wrappers
# -----------------------------------------------------------------------------
_ORIGINAL_COORD = multi_station_coord_transform.primed_to_unprimed
_ORIGINAL_ROTATION = multi_station_rotation.rotate_strain_tensor


def coord_identity(x_prime, y_prime, x0_prime, y0_prime, theta_deg):
    """Translate to the center but apply no angular rotation."""
    x_prime = np.asarray(x_prime, dtype=float)
    y_prime = np.asarray(y_prime, dtype=float)
    return x_prime - x0_prime, y_prime - y0_prime


def coord_reverse_theta(x_prime, y_prime, x0_prime, y0_prime, theta_deg):
    """Use the production coordinate transform with the opposite sign of theta."""
    return _ORIGINAL_COORD(
        x_prime,
        y_prime,
        x0_prime,
        y0_prime,
        -float(theta_deg),
    )


def rotation_identity(exx, eyy, exy, exz, ezy, ezz, theta_deg):
    """Return the local tensor unchanged."""
    return exx, eyy, exy, exz, ezy, ezz


def rotation_reverse_theta(exx, eyy, exy, exz, ezy, ezz, theta_deg):
    """Use the production tensor rotation with the opposite sign of theta."""
    return _ORIGINAL_ROTATION(
        exx,
        eyy,
        exy,
        exz,
        ezy,
        ezz,
        -float(theta_deg),
    )


@contextmanager
def apply_variant(name: str):
    """Temporarily patch production transform/rotation for one diagnostic variant."""
    multi_station_coord_transform.primed_to_unprimed = _ORIGINAL_COORD
    multi_station_rotation.rotate_strain_tensor = _ORIGINAL_ROTATION

    if name == "baseline":
        pass
    elif name == "coord_identity":
        multi_station_coord_transform.primed_to_unprimed = coord_identity
    elif name == "coord_reverse_theta":
        multi_station_coord_transform.primed_to_unprimed = coord_reverse_theta
    elif name == "rotation_identity":
        multi_station_rotation.rotate_strain_tensor = rotation_identity
    elif name == "rotation_reverse_theta":
        multi_station_rotation.rotate_strain_tensor = rotation_reverse_theta
    elif name == "both_identity":
        multi_station_coord_transform.primed_to_unprimed = coord_identity
        multi_station_rotation.rotate_strain_tensor = rotation_identity
    else:
        raise ValueError(f"Unknown variant: {name}")

    try:
        yield
    finally:
        multi_station_coord_transform.primed_to_unprimed = _ORIGINAL_COORD
        multi_station_rotation.rotate_strain_tensor = _ORIGINAL_ROTATION


# -----------------------------------------------------------------------------
# Forward evaluation
# -----------------------------------------------------------------------------
def run_forward(x0: float, y0: float) -> dict[str, np.ndarray]:
    df = forward_model_multi_station(
        pmax=PRESSURE,
        tpeak=1.0,
        d=0.0,
        time=np.array([1.0], dtype=float),
        x_prime=X_POINTS,
        y_prime=Y_POINTS,
        x0_prime=float(x0),
        y0_prime=float(y0),
        z=Z_POINTS,
        a=A,
        b=B,
        c=C,
        nu=NU,
        h=H,
        E=E,
        theta_deg=THETA_DEG,
        alpha=ALPHA,
        station_names=POINT_NAMES,
    )

    out = {}
    for component in COMPONENTS:
        out[component] = np.array(
            [float(df[f"{component}_{name}"].iloc[0]) for name in POINT_NAMES],
            dtype=float,
        )
    return out


def residual_vector(center: np.ndarray) -> np.ndarray:
    prediction = run_forward(float(center[0]), float(center[1]))
    return np.concatenate(
        [OBSERVED[c] - prediction[c] for c in COMPONENTS]
    )


def fit_center(x0: float, y0: float, center_bound: float):
    lower = np.array([x0 - center_bound, y0 - center_bound], dtype=float)
    upper = np.array([x0 + center_bound, y0 + center_bound], dtype=float)
    result = least_squares(
        residual_vector,
        x0=np.array([x0, y0], dtype=float),
        bounds=(lower, upper),
        x_scale="jac",
        method="trf",
    )
    return float(result.x[0]), float(result.x[1]), result


def compute_metrics(prediction: dict[str, np.ndarray]) -> dict[str, float]:
    obs = np.concatenate([OBSERVED[c] for c in COMPONENTS])
    pred = np.concatenate([prediction[c] for c in COMPONENTS])
    residual = obs - pred
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    mae = float(np.mean(np.abs(residual)))
    bias = float(np.mean(residual))
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((obs - np.mean(obs)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")
    corr = float(np.corrcoef(obs, pred)[0, 1]) if np.std(obs) > 0 and np.std(pred) > 0 else float("nan")
    return {
        "rmse_nstrain": rmse,
        "mae_nstrain": mae,
        "bias_nstrain": bias,
        "r2": r2,
        "pooled_correlation": corr,
    }


def build_prediction_rows(variant, x0, y0, prediction):
    rows = []
    for comp in COMPONENTS:
        for i, point in enumerate(POINT_NAMES):
            obs = float(OBSERVED[comp][i])
            pred = float(prediction[comp][i])
            rows.append(
                {
                    "variant": variant,
                    "x0_prime_m": x0,
                    "y0_prime_m": y0,
                    "point": point,
                    "x_prime_m": X_POINTS[i],
                    "y_prime_m": Y_POINTS[i],
                    "z_m": Z_POINTS[i],
                    "component": comp,
                    "comsol_nstrain": obs,
                    "analytical_nstrain": pred,
                    "residual_comsol_minus_analytical_nstrain": obs - pred,
                    "absolute_residual_nstrain": abs(obs - pred),
                }
            )
    return rows


def coordinate_audit(x0: float, y0: float) -> pd.DataFrame:
    x_local, y_local = _ORIGINAL_COORD(
        X_POINTS, Y_POINTS, x0, y0, THETA_DEG
    )
    return pd.DataFrame(
        {
            "point": POINT_NAMES,
            "x_prime_m": X_POINTS,
            "y_prime_m": Y_POINTS,
            "x_local_m": x_local,
            "y_local_m": y_local,
            "x_over_a": x_local / A,
            "y_over_b": y_local / B,
            "max_abs_normalized_horizontal": np.maximum(
                np.abs(x_local / A), np.abs(y_local / B)
            ),
            "z_m": Z_POINTS,
            "z_minus_h_m": Z_POINTS - H,
            "z_minus_h_over_c": (Z_POINTS - H) / C,
        }
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Diagnose source of COMSOL-vs-analytical pointwise mismatch."
    )
    parser.add_argument("--x0", type=float, default=REFERENCE_X0)
    parser.add_argument("--y0", type=float, default=REFERENCE_Y0)
    parser.add_argument("--center-bound", type=float, default=500.0)
    parser.add_argument("--no-fit-center", action="store_true")
    parser.add_argument(
        "--variant",
        choices=[
            "all",
            "baseline",
            "coord_identity",
            "coord_reverse_theta",
            "rotation_identity",
            "rotation_reverse_theta",
            "both_identity",
        ],
        default="all",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/diagnostics/comsol_analytical_mismatch"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    variants = [
        "baseline",
        "coord_identity",
        "coord_reverse_theta",
        "rotation_identity",
        "rotation_reverse_theta",
        "both_identity",
    ]
    if args.variant != "all":
        variants = [args.variant]

    print("=" * 82)
    print("COMSOL vs analytical pointwise mismatch diagnostic")
    print("=" * 82)
    print(f"Pressure       = {PRESSURE:.6g} Pa")
    print(f"E              = {E:.6g} Pa")
    print(f"nu             = {NU}")
    print(f"alpha          = {ALPHA}")
    print(f"h              = {H} m")
    print(f"a,b,c          = {A}, {B}, {C} m")
    print(f"theta           = {THETA_DEG} deg passed to production model")
    print(f"starting center = ({args.x0}, {args.y0}) m")
    print()

    summaries = []
    predictions_all = []
    audit_frames = []

    for variant in variants:
        print("-" * 82)
        print(f"VARIANT: {variant}")
        with apply_variant(variant):
            if args.no_fit_center:
                fitted_x0 = float(args.x0)
                fitted_y0 = float(args.y0)
                fit_result = None
            else:
                fitted_x0, fitted_y0, fit_result = fit_center(
                    args.x0, args.y0, args.center_bound
                )

            prediction = run_forward(fitted_x0, fitted_y0)
            metric = compute_metrics(prediction)

        summaries.append(
            {
                "variant": variant,
                "fitted_x0_prime_m": fitted_x0,
                "fitted_y0_prime_m": fitted_y0,
                "center_shift_x_m": fitted_x0 - args.x0,
                "center_shift_y_m": fitted_y0 - args.y0,
                **metric,
                "optimizer_cost": float(fit_result.cost) if fit_result is not None else np.nan,
                "optimizer_nfev": int(fit_result.nfev) if fit_result is not None else np.nan,
            }
        )
        predictions_all.extend(
            build_prediction_rows(variant, fitted_x0, fitted_y0, prediction)
        )

        audit = coordinate_audit(fitted_x0, fitted_y0)
        audit.insert(0, "variant", variant)
        audit_frames.append(audit)

        print(f"  fitted center = ({fitted_x0:.6f}, {fitted_y0:.6f}) m")
        print(f"  RMSE           = {metric['rmse_nstrain']:.6f} nstrain")
        print(f"  MAE            = {metric['mae_nstrain']:.6f} nstrain")
        print(f"  bias           = {metric['bias_nstrain']:.6f} nstrain")
        print(f"  R2             = {metric['r2']:.6f}")
        print(f"  pooled corr.   = {metric['pooled_correlation']:.6f}")

    summary_df = pd.DataFrame(summaries).sort_values("rmse_nstrain")
    prediction_df = pd.DataFrame(predictions_all)
    audit_df = pd.concat(audit_frames, ignore_index=True)

    summary_path = args.output_dir / "diagnostic_variant_summary.csv"
    prediction_path = args.output_dir / "diagnostic_variant_pointwise.csv"
    audit_path = args.output_dir / "diagnostic_coordinate_audit.csv"

    summary_df.to_csv(summary_path, index=False)
    prediction_df.to_csv(prediction_path, index=False)
    audit_df.to_csv(audit_path, index=False)

    print("\n" + "=" * 82)
    print("RANKED RESULTS")
    print("=" * 82)
    display_cols = [
        "variant",
        "rmse_nstrain",
        "mae_nstrain",
        "r2",
        "pooled_correlation",
        "fitted_x0_prime_m",
        "fitted_y0_prime_m",
    ]
    print(summary_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nSaved:")
    print(f"  {summary_path}")
    print(f"  {prediction_path}")
    print(f"  {audit_path}")


if __name__ == "__main__":
    main()
