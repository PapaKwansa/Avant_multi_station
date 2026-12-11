#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AVANT / COMSOL 6.4 steady-state analytical-validation workflow.

Purpose
-------
Validate the production AVANT analytical forward model against Larry's
COMSOL steady-state point-strain benchmark while allowing ONLY the horizontal
inclusion center, x0_prime and y0_prime, to be optimized.

The production forward model and Leonid's analytical strain equations are
used unchanged. This validation layer is responsible only for:

1. preserving the COMSOL global horizontal station coordinates;
2. converting COMSOL global z coordinates to analytical depths below the
   ground surface;
3. comparing COMSOL and analytical strains in dimensionless units; and
4. plotting point comparisons, residuals, parity, and horizontal fields.

Fixed physical parameters
-------------------------
    E       = 8 GPa
    alpha   = 0.7
    nu      = 0.25
    a       = 215 m
    b       = 400 m
    c       = 2.5 m
    pressure= 1 MPa
    theta   = 15 degrees, passed to the production forward model
    center  = (x0_prime, y0_prime) = (53, 141) m

The a=215 m and b=400 m values describe the effective rectangular
mesh/pressure domain used by Larry's steady-state COMSOL calculation. The
nominal graded-permeability lens has a=165 m and b=350 m; those smaller
values are not used for this particular mechanical benchmark.

Vertical-coordinate convention
------------------------------
The COMSOL model and the analytical model use different vertical references.
Larry confirmed that COMSOL uses:

    global COMSOL z = 0 m       at the TOP of the inclusion
    global COMSOL z = +520 m    at the ground surface
    global COMSOL z = +490 m    at the strainmeter points
    global COMSOL z = -2.5 m    at the inclusion center

The analytical equations instead require positive depth below the surface:

    analytical_depth = COMSOL_SURFACE_Z - COMSOL_GLOBAL_Z

Therefore:

    strainmeter analytical depth = 520 - 490   = 30 m
    inclusion-center depth h      = 520 - (-2.5) = 522.5 m

The old validation incorrectly passed COMSOL z=490 directly as analytical
z=490 m depth and used h=520 m as a center depth. That placed the analytical
observation points only about 30 m above the inclusion rather than 30 m below
the surface, producing strains near 1e-6 instead of the expected shallow
order of 1e-7.

Horizontal-coordinate convention
--------------------------------
The supplied COMSOL x and y values remain in the global input frame. They are
passed directly to ``forward_model_multi_station``, which performs the
established global-to-inclusion-frame transformation and rotates the computed
strain tensor back to the reported/global frame. No additional horizontal
rotation is applied in this validation script.

Unit convention
---------------
Larry's COMSOL export stores values from expressions such as
``solid2.eXX*1E9``. The current production forward model also returns strain
values multiplied by 1E9. This validation script converts both sources to
plain dimensionless strain immediately at the interface. All residuals,
metrics, CSV outputs, and plots are maintained as dimensionless strain.

For numerical conditioning only, the optimizer divides the dimensionless
strain residual vector by a fixed dimensionless strain scale of 1e-7. The
result is a unitless normalized residual and the least-squares optimum is
unchanged.

Field-color convention
----------------------
``--field-scale benchmark`` is the default:

* the exact strainmeter depth (30 m) uses +/-1e-7, matching the shallow COMSOL
  comparison scale;
* the inclusion top/center/bottom reference depths use ``--field-vmax``
  (default +/-1e-6);
* any other requested depth uses an automatic per-component 1/2/5 x 10^n
  scale so no artificial depth cutoff is introduced.

Use ``--field-scale fixed`` for one common user-specified scale at every
requested depth, or ``--field-scale auto`` for exploratory plots.

Outputs
-------
The script writes supplied-center and final point tables, station residuals,
component metrics, point-comparison, parity and residual figures, analytical
field figures, and ``validation_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from matplotlib.ticker import ScalarFormatter


# ============================================================================
# Repository import
# ============================================================================

REPO_ROOT = Path(__file__).resolve().parents[2]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from avant_model.model.forward_model_multi_station import (
    forward_model_multi_station,
)


# ============================================================================
# Fixed COMSOL benchmark parameters
# ============================================================================

# Homogeneous, isotropic, linear-elastic/poroelastic material parameters.
E = 8.0e9
ALPHA = 0.7
NU = 0.25

# Effective rectangular source domain used by Larry's steady-state COMSOL
# mechanical calculation. These are semi-dimensions, so the full horizontal
# dimensions are 430 m x 800 m.
#
# The separately defined graded-permeability lens has semi-dimensions
# 165 m x 350 m. Larry clarified that the steady-state strain benchmark is
# governed by the larger rectangular mesh/pressure domain below.
A = 215.0
B = 400.0
C = 2.5

PRESSURE = 1.0e6
THETA_DEG = 15.0

# Known horizontal center of the COMSOL source in the global x'-y' frame.
# This is the fixed center for the no-fit benchmark and the starting center
# for the optional center-recovery experiment.
REFERENCE_X0 = 53.0
REFERENCE_Y0 = 141.0
DEFAULT_CENTER_BOUND_M = 100.0

# ---------------------------------------------------------------------------
# COMSOL-to-analytical vertical-coordinate conversion
# ---------------------------------------------------------------------------
# Larry's COMSOL model uses z=0 at the TOP of the inclusion and positive z
# upward. Thus the ground surface is at +520 m, the strainmeters are at
# +490 m, and the inclusion center is at -2.5 m.
COMSOL_SURFACE_Z_M = 520.0
COMSOL_INCLUSION_TOP_Z_M = 0.0
COMSOL_INCLUSION_CENTER_Z_M = -C
COMSOL_INCLUSION_BOTTOM_Z_M = -2.0 * C

# Leonid's analytical h is the depth of the inclusion CENTER below the
# surface. Analytical z values are also positive depths below the surface.
INCLUSION_TOP_DEPTH_M = COMSOL_SURFACE_Z_M - COMSOL_INCLUSION_TOP_Z_M
H = COMSOL_SURFACE_Z_M - COMSOL_INCLUSION_CENTER_Z_M
INCLUSION_BOTTOM_DEPTH_M = COMSOL_SURFACE_Z_M - COMSOL_INCLUSION_BOTTOM_Z_M

COMPONENTS = ("eXX", "eYY", "eZZ", "eXY")
COMPONENT_LABELS = {
    "eXX": r"$\varepsilon_{xx}$",
    "eYY": r"$\varepsilon_{yy}$",
    "eZZ": r"$\varepsilon_{zz}$",
    "eXY": r"$\varepsilon_{xy}$",
}
COMPONENT_COLORS = {
    "eXX": "#1f77b4",
    "eYY": "#ff7f0e",
    "eZZ": "#2ca02c",
    "eXY": "#d62728",
}

# Interface conversions to dimensionless strain.
#
# Larry's COMSOL table contains expressions such as solid2.eXX*1E9, and the
# current production forward model multiplies dimensionless strain by 1E9
# before returning its dataframe. Convert both representations back to
# dimensionless strain immediately. No downstream scientific quantity keeps
# the multiplied-by-1E9 representation.
COMSOL_EXPORT_TO_DIMENSIONLESS = 1.0e-9
FORWARD_OUTPUT_TO_DIMENSIONLESS = 1.0e-9

# Fixed dimensionless strain scale used only to condition least_squares.
# Dividing every residual by the same positive constant changes neither the
# fitted center nor the relative weighting of observations.
OPTIMIZER_STRAIN_SCALE = 1.0e-7

# COMSOL screenshot-equivalent flood scales.
DEFAULT_FIELD_VMAX = 1.0e-6
DEFAULT_STRAINMETER_FIELD_VMAX = 1.0e-7
DEFAULT_FIELD_CMAP = "jet"
FIELD_SCALE_MODES = ("benchmark", "fixed", "auto")
AUTO_SCALE_TARGET_RATIO = 0.92


# ============================================================================
# COMSOL benchmark point locations
# ============================================================================

POINT_NAMES = np.array(
    [
        "P01",
        "P02",
        "P03",
        "P04",
        "P05",
        "P06",
        "P07",
        "P08",
    ],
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

# Raw vertical coordinates stored in Larry's COMSOL export [m].
COMSOL_Z_POINTS = np.full(
    POINT_NAMES.size,
    490.0,
    dtype=float,
)

# Convert the COMSOL global z coordinates to the positive-downward depths
# required by the analytical equations.
ANALYTICAL_DEPTH_POINTS = COMSOL_SURFACE_Z_M - COMSOL_Z_POINTS

# All current points are on one horizontal strainmeter plane.
STRAINMETER_DEPTH_M = float(ANALYTICAL_DEPTH_POINTS[0])


# ============================================================================
# COMSOL steady-state export values [solid2.eXX/eYY/eZZ/eXY * 1E9]
# ============================================================================

COMSOL_EXX_EXPORT_1E9 = np.array(
    [
        73.63700587446147,
        38.177622269176545,
        -20.711926992788396,
        113.76548439866951,
        73.68699639978034,
        72.2738128110553,
        83.66388216515473,
        110.22035848560935,
    ],
    dtype=float,
)

COMSOL_EYY_EXPORT_1E9 = np.array(
    [
        53.693636098227984,
        -10.78217997852442,
        42.129699867226186,
        83.3798702278945,
        70.58857207273256,
        38.57649604403331,
        79.55613039789043,
        83.35785707292456,
    ],
    dtype=float,
)

COMSOL_EZZ_EXPORT_1E9 = np.array(
    [
        -43.324471757987354,
        -8.81509028216544,
        -6.798327638113172,
        -67.56153293333608,
        -48.83583100867057,
        -37.607872661611545,
        -55.43465575856836,
        -66.29445366251169,
    ],
    dtype=float,
)

COMSOL_EXY_EXPORT_1E9 = np.array(
    [
        -23.588311335427274,
        25.459857209160585,
        -11.84176208553133,
        -8.408355567958079,
        8.56768518146568,
        -23.417601686797905,
        1.5589895913234326,
        -10.868336660671023,
    ],
    dtype=float,
)

# Convert the exported *1E9 numbers to dimensionless strain at ingestion.
# Every validation calculation below uses these dimensionless arrays.
OBSERVED = {
    "eXX": COMSOL_EXX_EXPORT_1E9 * COMSOL_EXPORT_TO_DIMENSIONLESS,
    "eYY": COMSOL_EYY_EXPORT_1E9 * COMSOL_EXPORT_TO_DIMENSIONLESS,
    "eZZ": COMSOL_EZZ_EXPORT_1E9 * COMSOL_EXPORT_TO_DIMENSIONLESS,
    "eXY": COMSOL_EXY_EXPORT_1E9 * COMSOL_EXPORT_TO_DIMENSIONLESS,
}


# ============================================================================
# CLI
# ============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the AVANT production analytical model against the "
            "COMSOL steady-state point-strain benchmark, optimizing only "
            "x0_prime and y0_prime."
        )
    )

    parser.add_argument(
        "--x0",
        type=float,
        default=REFERENCE_X0,
        help=(
            f"Starting/supplied x0_prime [m]. Default: {REFERENCE_X0:g}."
        ),
    )

    parser.add_argument(
        "--y0",
        type=float,
        default=REFERENCE_Y0,
        help=(
            f"Starting/supplied y0_prime [m]. Default: {REFERENCE_Y0:g}."
        ),
    )

    parser.add_argument(
        "--center-bound",
        type=float,
        default=DEFAULT_CENTER_BOUND_M,
        help=(
            "Half-width [m] of the x0/y0 optimization bounds around the "
            f"supplied starting center. Default: {DEFAULT_CENTER_BOUND_M:g}."
        ),
    )

    parser.add_argument(
        "--no-fit-center",
        action="store_true",
        help="Skip center optimization and use the supplied x0/y0 directly.",
    )

    parser.add_argument(
        "--depths",
        type=float,
        nargs="+",
        default=[STRAINMETER_DEPTH_M, H],
        help=(
            "Analytical depths below the ground surface [m, positive "
            "downward] for contour fields. Default: the 30 m strainmeter "
            "plane and the 522.5 m inclusion-center plane."
        ),
    )

    parser.add_argument("--xmin", type=float, default=-700.0)
    parser.add_argument("--xmax", type=float, default=700.0)
    parser.add_argument("--ymin", type=float, default=-700.0)
    parser.add_argument("--ymax", type=float, default=700.0)

    parser.add_argument(
        "--grid",
        type=int,
        default=181,
        help="Contour grid points per horizontal direction. Default: 181.",
    )

    parser.add_argument(
        "--levels",
        type=int,
        default=41,
        help="Filled-contour levels per field. Default: 41.",
    )

    parser.add_argument(
        "--field-scale",
        choices=FIELD_SCALE_MODES,
        default="benchmark",
        help=(
            "Color-scale mode. 'benchmark' uses +/-1e-7 at the exact 30 m "
            "strainmeter depth, +/-field-vmax at the inclusion reference "
            "depths, and auto scaling elsewhere. 'fixed' uses field-vmax "
            "at every depth. 'auto' uses a rounded per-component scale."
        ),
    )

    parser.add_argument(
        "--field-vmax",
        type=float,
        default=DEFAULT_FIELD_VMAX,
        help=(
            "Absolute symmetric strain limit used by fixed mode and by the "
            "benchmark inclusion-level plots. Default: 1e-6."
        ),
    )

    parser.add_argument(
        "--strainmeter-field-vmax",
        type=float,
        default=DEFAULT_STRAINMETER_FIELD_VMAX,
        help=(
            "Absolute symmetric strain limit for the exact strainmeter "
            "depth in benchmark mode. Default: 1e-7."
        ),
    )

    parser.add_argument(
        "--field-cmap",
        type=str,
        default=DEFAULT_FIELD_CMAP,
        help=(
            "Matplotlib colormap for analytical flood plots. Default: jet "
            "to approximate the supplied COMSOL spectrum."
        ),
    )

    parser.add_argument(
        "--annotate-comsol-points",
        action="store_true",
        help=(
            "Annotate the COMSOL benchmark values on the analytical contour at "
            "their converted 30 m depth below the ground surface."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/validation/comsol_a215_b400"),
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively after saving.",
    )

    return parser.parse_args()


# ============================================================================
# Forward model -- production analytical model unchanged
# ============================================================================


def run_steady_forward(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    x0: float,
    y0: float,
    names: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Evaluate the production analytical model at the steady 1 MPa benchmark.

    The benchmark is evaluated at the pressure peak by preserving the
    production model's time/pressure convention:

        time = [1]
        tpeak = 1 s
        pmax = 1 MPa
        d = 0

    The x and y inputs are global COMSOL-frame coordinates. The
    production forward model performs the established horizontal translation
    and rotation. The z input supplied here must already be analytical depth
    below the ground surface; this script performs that vertical conversion
    before calling this function.
    """

    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()
    names = np.asarray(names, dtype=str).ravel()

    if not (x.size == y.size == z.size == names.size):
        raise ValueError("x, y, z, and names must have equal lengths.")

    df = forward_model_multi_station(
        pmax=PRESSURE,
        tpeak=1.0,
        d=0.0,
        time=np.array([1.0], dtype=float),
        x_prime=x,
        y_prime=y,
        x0_prime=float(x0),
        y0_prime=float(y0),
        z=z,
        a=A,
        b=B,
        c=C,
        nu=NU,
        h=H,
        E=E,
        theta_deg=THETA_DEG,
        alpha=ALPHA,
        station_names=names,
    )

    prediction: dict[str, np.ndarray] = {}
    for component in COMPONENTS:
        prediction[component] = np.array(
            [float(df[f"{component}_{name}"].iloc[0]) for name in names],
            dtype=float,
        )

    # The current production forward model returns dimensionless strain
    # multiplied by 1E9. Convert once at this interface so every quantity
    # returned by this validation wrapper is dimensionless strain.
    prediction = {
        component: values * FORWARD_OUTPUT_TO_DIMENSIONLESS
        for component, values in prediction.items()
    }

    return prediction


# ============================================================================
# Center optimization
# ============================================================================


def residual_vector(center: np.ndarray) -> np.ndarray:
    """Return unitless normalized residuals for center optimization.

    COMSOL observations and analytical predictions are dimensionless strain.
    Their residuals are divided by ``OPTIMIZER_STRAIN_SCALE`` (also a
    dimensionless strain) so scipy's stopping tolerances operate on values
    near order one. Because every residual is divided by the same positive
    constant, this does not change the least-squares optimum or relative
    observation weighting.
    """
    x0, y0 = map(float, center)

    predicted = run_steady_forward(
        X_POINTS,
        Y_POINTS,
        ANALYTICAL_DEPTH_POINTS,
        x0=x0,
        y0=y0,
        names=POINT_NAMES,
    )

    residual_dimensionless = np.concatenate(
        [OBSERVED[component] - predicted[component] for component in COMPONENTS]
    )
    return residual_dimensionless / OPTIMIZER_STRAIN_SCALE


# ============================================================================
# Metrics / tables
# ============================================================================


def metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Return metrics in dimensionless strain units."""
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    residual = observed - predicted

    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    bias = float(np.mean(residual))
    max_abs = float(np.max(np.abs(residual)))

    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((observed - np.mean(observed)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")

    return {
        "rmse_strain": rmse,
        "mae_strain": mae,
        "bias_observed_minus_model_strain": bias,
        "max_abs_residual_strain": max_abs,
        "r2": r2,
    }


def build_validation_table(prediction: dict[str, np.ndarray]) -> pd.DataFrame:
    records = []

    for component in COMPONENTS:
        for index, name in enumerate(POINT_NAMES):
            observed = float(OBSERVED[component][index])
            predicted = float(prediction[component][index])
            residual = observed - predicted

            records.append(
                {
                    "point": name,
                    "x_m": X_POINTS[index],
                    "y_m": Y_POINTS[index],
                    "comsol_global_z_m": COMSOL_Z_POINTS[index],
                    "analytical_depth_below_surface_m": ANALYTICAL_DEPTH_POINTS[index],
                    "component": component,
                    "comsol_strain": observed,
                    "analytical_strain": predicted,
                    "residual_comsol_minus_analytical_strain": residual,
                    "absolute_residual_strain": abs(residual),
                }
            )

    return pd.DataFrame.from_records(records)


def build_station_residual_table(
    prediction: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows = []
    for index, name in enumerate(POINT_NAMES):
        residuals = np.array(
            [OBSERVED[c][index] - prediction[c][index] for c in COMPONENTS],
            dtype=float,
        )
        rows.append(
            {
                "point": name,
                "x_m": X_POINTS[index],
                "y_m": Y_POINTS[index],
                "comsol_global_z_m": COMSOL_Z_POINTS[index],
                "analytical_depth_below_surface_m": ANALYTICAL_DEPTH_POINTS[index],
                "eXX_residual_strain": residuals[0],
                "eYY_residual_strain": residuals[1],
                "eZZ_residual_strain": residuals[2],
                "eXY_residual_strain": residuals[3],
                "residual_vector_norm_strain": float(np.linalg.norm(residuals)),
            }
        )
    return pd.DataFrame.from_records(rows)


# ============================================================================
# Publication plotting helpers
# ============================================================================


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.titlesize": 16,
            "axes.titleweight": "bold",
            "axes.labelsize": 14,
            "axes.labelweight": "bold",
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "axes.linewidth": 1.4,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: plt.Figure, png_path: Path, *, show: bool = False) -> None:
    """Save one figure as PNG and PDF, optionally display it, then close it."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(png_path.with_suffix(".pdf"), bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_point_comparison(
    table: pd.DataFrame,
    output_dir: Path,
    show: bool,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), constrained_layout=False)

    for ax, component in zip(axes.flat, COMPONENTS):
        subset = table[table["component"] == component]
        x = subset["point"].to_numpy()
        observed = subset["comsol_strain"].to_numpy(dtype=float)
        analytical = subset["analytical_strain"].to_numpy(dtype=float)

        index = np.arange(len(x))
        color = COMPONENT_COLORS[component]

        ax.plot(
            index,
            observed,
            "o-",
            color="black",
            linewidth=1.8,
            markersize=6,
            markerfacecolor="white",
            markeredgewidth=1.5,
            label="COMSOL 6.4",
        )
        ax.plot(
            index,
            analytical,
            "s--",
            color=color,
            linewidth=2.2,
            markersize=5.5,
            label="Analytical",
        )

        ax.axhline(0.0, color="0.35", linewidth=0.9)
        ax.set_xticks(index)
        ax.set_xticklabels(x)
        ax.set_title(COMPONENT_LABELS[component], fontweight="bold")
        ax.set_ylabel("Strain (dimensionless)", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.18, linestyle="--")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        frameon=False,
        fontsize=12,
    )
    fig.suptitle(
        f"COMSOL 6.4 vs analytical point strains at {STRAINMETER_DEPTH_M:g} m depth",
        fontsize=20,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.12,
        top=0.91,
        wspace=0.18,
        hspace=0.22,
    )
    path = output_dir / "comsol_vs_analytical_points.png"
    save_figure(fig, path, show=show)


def plot_parity(
    table: pd.DataFrame,
    output_dir: Path,
    show: bool,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 8.0))

    all_obs = table["comsol_strain"].to_numpy(dtype=float)
    all_pred = table["analytical_strain"].to_numpy(dtype=float)

    finite = np.isfinite(all_obs) & np.isfinite(all_pred)
    all_obs = all_obs[finite]
    all_pred = all_pred[finite]

    scale = float(
        max(
            np.max(np.abs(all_obs)),
            np.max(np.abs(all_pred)),
            np.finfo(float).eps,
        )
    )

    plot_limit = 1.08 * scale

    ax.plot(
        [-plot_limit, plot_limit],
        [-plot_limit, plot_limit],
        color="black",
        linestyle="--",
        linewidth=1.6,
        label="1:1",
    )

    for component in COMPONENTS:
        subset = table[table["component"] == component]
        ax.scatter(
            subset["comsol_strain"],
            subset["analytical_strain"],
            s=58,
            color=COMPONENT_COLORS[component],
            edgecolor="black",
            linewidth=0.5,
            alpha=0.9,
            label=COMPONENT_LABELS[component],
        )

    ax.set_xlim(-plot_limit, plot_limit)
    ax.set_ylim(-plot_limit, plot_limit)
    ax.set_xlabel("COMSOL 6.4 strain (dimensionless)", fontweight="bold")
    ax.set_ylabel("Analytical strain (dimensionless)", fontweight="bold")
    ax.set_title("COMSOL vs analytical point-strain parity", fontweight="bold", fontsize=18)
    ax.grid(True, alpha=0.18, linestyle="--")
    ax.legend(frameon=False, fontsize=11)
    ax.set_aspect("equal", adjustable="box")

    save_figure(
        fig,
        output_dir / "comsol_vs_analytical_parity.png",
        show=show,
    )


def plot_residuals(
    table: pd.DataFrame,
    output_dir: Path,
    show: bool,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), constrained_layout=True)

    for ax, component in zip(axes.flat, COMPONENTS):
        subset = table[table["component"] == component]
        x = np.arange(len(subset))
        residual = subset["residual_comsol_minus_analytical_strain"].to_numpy(dtype=float)
        color = COMPONENT_COLORS[component]

        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.bar(x, residual, color=color, alpha=0.72, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(subset["point"])
        ax.set_title(COMPONENT_LABELS[component], fontweight="bold")
        ax.set_ylabel("COMSOL − analytical (dimensionless)", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.18, linestyle="--")

    fig.suptitle(
        f"Point-strain residuals at {STRAINMETER_DEPTH_M:g} m depth below surface",
        fontsize=20,
        fontweight="bold",
        y=1.01,
    )

    save_figure(
        fig,
        output_dir / "point_residuals.png",
        show=show,
    )


def validate_vertical_mapping() -> None:
    """Fail early if the benchmark vertical-reference conversion is inconsistent."""
    if not np.allclose(ANALYTICAL_DEPTH_POINTS, STRAINMETER_DEPTH_M):
        raise ValueError(
            "The current COMSOL point dataset is expected to lie on one "
            "horizontal strainmeter plane."
        )

    if not np.isclose(STRAINMETER_DEPTH_M, 30.0):
        raise ValueError(
            "Expected COMSOL z=490 m with a surface at z=520 m to map to "
            "30 m analytical depth."
        )

    if not np.isclose(H - C, INCLUSION_TOP_DEPTH_M):
        raise ValueError("Analytical h and c do not reproduce the inclusion top depth.")

    if not np.isclose(H + C, INCLUSION_BOTTOM_DEPTH_M):
        raise ValueError("Analytical h and c do not reproduce the inclusion bottom depth.")


def _auto_field_vmax(field: np.ndarray) -> float:
    """Return a readable rounded 1/2/5 x 10^n symmetric plotting limit."""
    finite_abs = np.abs(np.asarray(field, dtype=float))
    finite_abs = finite_abs[np.isfinite(finite_abs)]
    if finite_abs.size == 0:
        raise RuntimeError("Cannot determine field scale from non-finite values.")

    max_abs = float(np.max(finite_abs))
    if max_abs == 0.0:
        return 1.0

    target = max_abs / AUTO_SCALE_TARGET_RATIO
    exponent = np.floor(np.log10(target))
    base = target / (10.0 ** exponent)

    if base <= 1.0:
        nice = 1.0
    elif base <= 2.0:
        nice = 2.0
    elif base <= 5.0:
        nice = 5.0
    else:
        nice = 10.0

    return float(nice * (10.0 ** exponent))


def choose_field_vmax(
    field: np.ndarray,
    *,
    depth: float,
    mode: str,
    fixed_vmax: float,
    strainmeter_vmax: float,
) -> float:
    """Choose a color limit without changing or normalizing the field values."""
    if fixed_vmax <= 0.0 or strainmeter_vmax <= 0.0:
        raise ValueError("Field color limits must be positive.")

    if mode == "fixed":
        return float(fixed_vmax)

    if mode == "auto":
        return _auto_field_vmax(field)

    if mode != "benchmark":
        raise ValueError(f"Unknown field-scale mode: {mode!r}")

    # The benchmark mode uses COMSOL-equivalent fixed scales only at the
    # physically corresponding reference planes. There is no arbitrary cutoff
    # such as depth < 490 m; all non-reference depths use automatic scaling.
    if np.isclose(depth, STRAINMETER_DEPTH_M):
        return float(strainmeter_vmax)

    if any(
        np.isclose(depth, reference_depth)
        for reference_depth in (
            INCLUSION_TOP_DEPTH_M,
            H,
            INCLUSION_BOTTOM_DEPTH_M,
        )
    ):
        return float(fixed_vmax)

    return _auto_field_vmax(field)


def validate_depth(depth: float) -> None:
    max_depth = H + C
    if depth <= 0.0:
        raise ValueError(
            f"Invalid field depth {depth:g} m: depth must be > 0 m; z=0 is not permitted."
        )
    if depth > max_depth:
        raise ValueError(
            f"Invalid field depth {depth:g} m: it is deeper than the bottom of the "
            f"lens at h+c = {max_depth:g} m."
        )


def compute_field(
    depth: float,
    *,
    x0: float,
    y0: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    grid: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    validate_depth(float(depth))

    if grid < 2:
        raise ValueError("grid must be at least 2.")

    x_values = np.linspace(xmin, xmax, grid)
    y_values = np.linspace(ymin, ymax, grid)
    X, Y = np.meshgrid(x_values, y_values)

    x_flat = X.ravel()
    y_flat = Y.ravel()
    z_flat = np.full_like(x_flat, float(depth), dtype=float)
    names = np.array([f"G{i:06d}" for i in range(x_flat.size)], dtype=str)

    prediction = run_steady_forward(
        x_flat,
        y_flat,
        z_flat,
        x0=x0,
        y0=y0,
        names=names,
    )

    fields = {
        component: prediction[component].reshape(X.shape)
        for component in COMPONENTS
    }

    return X, Y, fields


def lens_footprint(x0: float, y0: float) -> np.ndarray:
    """
    Return the physical horizontal footprint of the AVANT lens.

    Local lens coordinates:
        x_local spans [-a, +a]
        y_local spans [-b, +b]

    theta_deg is the clockwise orientation used by the AVANT geometry.
    """

    corners_local = np.array(
        [
            [-A, -B],
            [ A, -B],
            [ A,  B],
            [-A,  B],
            [-A, -B],
        ],
        dtype=float,
    )

    theta = np.deg2rad(THETA_DEG)

    # Clockwise rotation for ROW vectors.
    rotation_clockwise = np.array(
        [
            [ np.cos(theta), -np.sin(theta)],
            [ np.sin(theta),  np.cos(theta)],
        ],
        dtype=float,
    )

    corners_global = (
        corners_local
        @ rotation_clockwise
    )

    corners_global[:, 0] += float(x0)
    corners_global[:, 1] += float(y0)

    return corners_global

def plot_field(
    X: np.ndarray,
    Y: np.ndarray,
    fields: dict[str, np.ndarray],
    *,
    depth: float,
    x0: float,
    y0: float,
    levels: int,
    field_scale: str,
    field_vmax: float,
    strainmeter_field_vmax: float,
    field_cmap: str,
    annotate_comsol_points: bool,
    output_dir: Path,
    show: bool,
) -> None:
    labels = COMPONENT_LABELS
    footprint = lens_footprint(x0, y0)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13.8, 11.2),
        constrained_layout=True,
    )

    if field_vmax <= 0.0:
        raise ValueError("field_vmax must be positive.")
    if strainmeter_field_vmax <= 0.0:
        raise ValueError("strainmeter_field_vmax must be positive.")

    for ax, component in zip(axes.flat, COMPONENTS):
        field = np.asarray(fields[component], dtype=float)

        if not np.all(np.isfinite(field)):
            raise RuntimeError(f"Non-finite {component} contour field.")

        component_vmax = choose_field_vmax(
            field,
            depth=depth,
            mode=field_scale,
            fixed_vmax=field_vmax,
            strainmeter_vmax=strainmeter_field_vmax,
        )
        contour_levels = np.linspace(-component_vmax, component_vmax, levels)

        contour = ax.contourf(
            X,
            Y,
            field,
            levels=contour_levels,
            cmap=field_cmap,
            extend="both",
        )

        cbar = fig.colorbar(contour, ax=ax, shrink=0.90)
        cbar.set_label("Strain (dimensionless)", fontweight="bold")

        # Match the COMSOL screenshot convention: for +/-1e-6, show
        # ticks -10 ... +10 with a common x10^-7 multiplier.
        tick_step = component_vmax / 5.0
        ticks = np.arange(
            -component_vmax,
            component_vmax + 0.5 * tick_step,
            tick_step,
        )
        cbar.set_ticks(ticks)
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-7, -7))
        cbar.ax.yaxis.set_major_formatter(formatter)

        ax.plot(
            footprint[:, 0],
            footprint[:, 1],
            linestyle="--",
            linewidth=1.8,
            color="black",
        )

        ax.plot(
            x0,
            y0,
            marker="+",
            markersize=14,
            markeredgewidth=2.2,
            color="black",
        )

        # Show the same global x-y station locations on every horizontal
        # analytical depth slice. They are actual COMSOL observation points
        # only on the converted strainmeter plane at 30 m below the surface.
        ax.scatter(
            X_POINTS,
            Y_POINTS,
            s=38,
            facecolors="white",
            edgecolors="black",
            linewidths=0.9,
            zorder=10,
        )

        # The COMSOL export reports global z=490 m; after vertical
        # conversion those observations belong on the 30 m analytical-depth
        # contour, not on an analytical z=490 m contour.
        if np.isclose(depth, STRAINMETER_DEPTH_M) and annotate_comsol_points:
            values = OBSERVED[component]
            for px, py, value in zip(X_POINTS, Y_POINTS, values):
                ax.annotate(
                    f"{value:.2e}",
                    (px, py),
                    xytext=(6, 6),
                    textcoords="offset points",
                    fontsize=8.2,
                    color="black",
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.72,
                    },
                    zorder=11,
                )

        ax.set_title(labels[component], fontweight="bold", fontsize=17)
        ax.set_xlabel("x (m)", fontweight="bold")
        ax.set_ylabel("y (m)", fontweight="bold")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.16, linestyle="--")

    fig.suptitle(
        "AVANT analytical steady-state strain field "
        f"at depth {depth:g} m below ground surface",
        fontsize=20,
        fontweight="bold",
    )

    parameter_text = (
        rf"$a={A:g}$ m, $b={B:g}$ m, $c={C:g}$ m, "
        rf"$h_{{center}}={H:g}$ m, "
        rf"$\theta={THETA_DEG:g}^\circ$, "
        rf"$x'_0={x0:.3f}$ m, $y'_0={y0:.3f}$ m"
        "\n"
        rf"$P={PRESSURE:.2e}$ Pa, $E={E:.2e}$ Pa, "
        rf"$\nu={NU:g}$, $\alpha={ALPHA:g}$"
    )

    fig.text(
        0.5,
        -0.005,
        parameter_text,
        ha="center",
        va="bottom",
        fontsize=11.5,
    )

    basename = (
        f"analytical_strain_field_depth_{depth:g}m".replace(".", "p")
    )

    save_figure(
        fig,
        output_dir / f"{basename}.png",
        show=show,
    )


# ============================================================================
# Main
# ============================================================================


def main() -> None:
    args = parse_args()
    configure_plot_style()
    validate_vertical_mapping()

    if args.center_bound <= 0.0:
        raise ValueError("--center-bound must be positive.")
    if args.levels < 3:
        raise ValueError("--levels must be at least 3.")
    if args.field_vmax <= 0.0:
        raise ValueError("--field-vmax must be positive.")
    if args.strainmeter_field_vmax <= 0.0:
        raise ValueError("--strainmeter-field-vmax must be positive.")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("AVANT / COMSOL STEADY-STATE CENTER-OPTIMIZATION VALIDATION")
    print("=" * 78)

    print("\nFixed COMSOL benchmark parameters")
    print(f"  E          = {E:.6g} Pa")
    print(f"  alpha      = {ALPHA}")
    print(f"  nu         = {NU}")
    print(f"  pressure   = {PRESSURE:.6g} Pa")
    print(f"  a          = {A} m  (2a = {2*A} m)")
    print(f"  b          = {B} m  (2b = {2*B} m)")
    print(f"  c          = {C} m  (2c = {2*C} m)")
    print(f"  theta      = {THETA_DEG} deg passed to production model")
    print(f"  supplied horizontal center = ({args.x0}, {args.y0}) m")

    print("\nVertical-coordinate mapping")
    print(f"  COMSOL surface z                 = {COMSOL_SURFACE_Z_M:g} m")
    print(f"  COMSOL strainmeter z             = {COMSOL_Z_POINTS[0]:g} m")
    print(f"  analytical strainmeter depth     = {STRAINMETER_DEPTH_M:g} m")
    print(f"  analytical inclusion top depth   = {INCLUSION_TOP_DEPTH_M:g} m")
    print(f"  analytical inclusion center h    = {H:g} m")
    print(f"  analytical inclusion bottom depth= {INCLUSION_BOTTOM_DEPTH_M:g} m")

    # ------------------------------------------------------------------
    # Supplied-center calculation
    # ------------------------------------------------------------------

    supplied_prediction = run_steady_forward(
        X_POINTS,
        Y_POINTS,
        ANALYTICAL_DEPTH_POINTS,
        x0=args.x0,
        y0=args.y0,
        names=POINT_NAMES,
    )

    supplied_table = build_validation_table(supplied_prediction)
    supplied_table.to_csv(
        output_dir / "point_comparison_supplied_center.csv",
        index=False,
    )

    supplied_metrics = {}
    print("\nSupplied-center comparison")

    for component in COMPONENTS:
        component_metrics = metrics(
            OBSERVED[component],
            supplied_prediction[component],
        )
        supplied_metrics[component] = component_metrics
        print(
            f"  {component}: "
            f"RMSE={component_metrics['rmse_strain']:.4e} dimensionless strain, "
            f"MAE={component_metrics['mae_strain']:.4e}, "
            f"bias={component_metrics['bias_observed_minus_model_strain']:.4e}"
        )

    supplied_all_observed = np.concatenate([OBSERVED[c] for c in COMPONENTS])
    supplied_all_predicted = np.concatenate([supplied_prediction[c] for c in COMPONENTS])
    supplied_metrics["overall"] = metrics(
        supplied_all_observed,
        supplied_all_predicted,
    )

    # ------------------------------------------------------------------
    # Center-only optimization
    # ------------------------------------------------------------------

    final_x0 = float(args.x0)
    final_y0 = float(args.y0)
    optimization_record = None

    if not args.no_fit_center:
        print("\nOptimizing ONLY x0_prime and y0_prime")

        bound = float(args.center_bound)
        lower = np.array([args.x0 - bound, args.y0 - bound], dtype=float)
        upper = np.array([args.x0 + bound, args.y0 + bound], dtype=float)

        result = least_squares(
            residual_vector,
            x0=np.array([args.x0, args.y0], dtype=float),
            bounds=(lower, upper),
            x_scale="jac",
            method="trf",
            verbose=1,
        )

        final_x0 = float(result.x[0])
        final_y0 = float(result.x[1])

        optimization_record = {
            "optimized_parameters": ["x0_prime", "y0_prime"],
            "optimization_residual_definition": (
                "(COMSOL dimensionless strain - analytical dimensionless strain) "
                "/ OPTIMIZER_STRAIN_SCALE"
            ),
            "optimizer_strain_scale_dimensionless": OPTIMIZER_STRAIN_SCALE,
            "fixed_parameters": {
                "E_Pa": E,
                "alpha": ALPHA,
                "nu": NU,
                "a_m": A,
                "b_m": B,
                "c_m": C,
                "pressure_Pa": PRESSURE,
                "theta_deg_passed_to_forward_model": THETA_DEG,
                "comsol_surface_z_m": COMSOL_SURFACE_Z_M,
                "comsol_inclusion_top_z_m": COMSOL_INCLUSION_TOP_Z_M,
                "comsol_inclusion_center_z_m": COMSOL_INCLUSION_CENTER_Z_M,
                "comsol_strainmeter_z_m": float(COMSOL_Z_POINTS[0]),
                "analytical_strainmeter_depth_m": STRAINMETER_DEPTH_M,
                "analytical_inclusion_top_depth_m": INCLUSION_TOP_DEPTH_M,
                "analytical_inclusion_center_depth_h_m": H,
                "analytical_inclusion_bottom_depth_m": INCLUSION_BOTTOM_DEPTH_M,
            },
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "nfev": int(result.nfev),
            "cost": float(result.cost),
            "optimality": float(result.optimality),
            "x0_prime_m": final_x0,
            "y0_prime_m": final_y0,
            "x0_shift_m": final_x0 - args.x0,
            "y0_shift_m": final_y0 - args.y0,
            "lower_bounds_m": lower.tolist(),
            "upper_bounds_m": upper.tolist(),
        }

        print(f"\n  fitted x0_prime = {final_x0:.6f} m")
        print(f"  fitted y0_prime = {final_y0:.6f} m")
        print(
            "  center shift = "
            f"({final_x0 - args.x0:+.6f}, "
            f"{final_y0 - args.y0:+.6f}) m"
        )
    else:
        optimization_record = {
            "performed": False,
            "reason": "--no-fit-center",
        }

    # ------------------------------------------------------------------
    # Final comparison using fitted center
    # ------------------------------------------------------------------

    final_prediction = run_steady_forward(
        X_POINTS,
        Y_POINTS,
        ANALYTICAL_DEPTH_POINTS,
        x0=final_x0,
        y0=final_y0,
        names=POINT_NAMES,
    )

    final_table = build_validation_table(final_prediction)
    final_table.to_csv(
        output_dir / "point_comparison_final.csv",
        index=False,
    )

    build_station_residual_table(final_prediction).to_csv(
        output_dir / "point_residuals_by_station.csv",
        index=False,
    )

    final_metrics = {}
    print("\nFinal pointwise comparison")

    for component in COMPONENTS:
        component_metrics = metrics(
            OBSERVED[component],
            final_prediction[component],
        )
        final_metrics[component] = component_metrics
        print(
            f"  {component}: "
            f"RMSE={component_metrics['rmse_strain']:.4e} dimensionless strain, "
            f"MAE={component_metrics['mae_strain']:.4e}, "
            f"bias={component_metrics['bias_observed_minus_model_strain']:.4e}, "
            f"R2={component_metrics['r2']:.4f}"
        )

    all_observed = np.concatenate([OBSERVED[c] for c in COMPONENTS])
    all_predicted = np.concatenate([final_prediction[c] for c in COMPONENTS])
    final_metrics["overall"] = metrics(all_observed, all_predicted)

    print("\nOverall")
    print(f"  RMSE = {final_metrics['overall']['rmse_strain']:.6e} strain (dimensionless)")
    print(f"  MAE  = {final_metrics['overall']['mae_strain']:.6e} strain")
    print(f"  bias = {final_metrics['overall']['bias_observed_minus_model_strain']:.6e} strain")
    print(f"  R2   = {final_metrics['overall']['r2']:.6f}")

    # ------------------------------------------------------------------
    # Save machine-readable report
    # ------------------------------------------------------------------

    report = {
        "workflow": {
            "description": (
                "Steady-state validation of the production AVANT analytical "
                "forward model against COMSOL 6.4 point strains; only x0_prime "
                "and y0_prime are optimized."
            ),
            "horizontal_coordinate_handling": (
                "Global COMSOL x-y coordinates are passed to the production "
                "forward model, which transforms them to the inclusion frame."
            ),
            "vertical_coordinate_conversion": (
                "analytical_depth = COMSOL_surface_z - COMSOL_global_z"
            ),
            "units": "dimensionless strain",
            "comsol_export_to_dimensionless_factor": COMSOL_EXPORT_TO_DIMENSIONLESS,
            "forward_output_to_dimensionless_factor": FORWARD_OUTPUT_TO_DIMENSIONLESS,
            "optimizer_strain_scale_dimensionless": OPTIMIZER_STRAIN_SCALE,
        },
        "benchmark": {
            "E_Pa": E,
            "alpha": ALPHA,
            "nu": NU,
            "pressure_Pa": PRESSURE,
            "a_m": A,
            "b_m": B,
            "c_m": C,
            "full_EW_dimension_m": 2.0 * A,
            "full_NS_dimension_m": 2.0 * B,
            "full_thickness_m": 2.0 * C,
            "theta_deg_passed_to_forward_model": THETA_DEG,
            "comsol_vertical_coordinates_m": {
                "ground_surface": COMSOL_SURFACE_Z_M,
                "inclusion_top": COMSOL_INCLUSION_TOP_Z_M,
                "inclusion_center": COMSOL_INCLUSION_CENTER_Z_M,
                "inclusion_bottom": COMSOL_INCLUSION_BOTTOM_Z_M,
                "strainmeter_plane": float(COMSOL_Z_POINTS[0]),
            },
            "analytical_depths_below_surface_m": {
                "strainmeter_plane": STRAINMETER_DEPTH_M,
                "inclusion_top": INCLUSION_TOP_DEPTH_M,
                "inclusion_center_h": H,
                "inclusion_bottom": INCLUSION_BOTTOM_DEPTH_M,
            },
        },
        "center": {
            "supplied_x0_prime_m": float(args.x0),
            "supplied_y0_prime_m": float(args.y0),
            "final_x0_prime_m": final_x0,
            "final_y0_prime_m": final_y0,
        },
        "center_optimization": optimization_record,
        "supplied_center_metrics": supplied_metrics,
        "final_metrics": final_metrics,
        "field_depth_rule": {
            "minimum_exclusive_m": 0.0,
            "maximum_inclusive_m": H + C,
        },
        "field_depths_below_surface_m": [float(depth) for depth in args.depths],
        "field_color_scale": {
            "mode": str(args.field_scale),
            "inclusion_or_fixed_vmax_strain": float(args.field_vmax),
            "strainmeter_vmax_strain": float(args.strainmeter_field_vmax),
            "cmap": str(args.field_cmap),
            "non_reference_depth_behavior_in_benchmark_mode": "auto",
        },
    }

    with open(output_dir / "validation_summary.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    # ------------------------------------------------------------------
    # Comparison plots
    # ------------------------------------------------------------------

    plot_point_comparison(
        final_table,
        output_dir=output_dir,
        show=args.show,
    )

    plot_parity(
        final_table,
        output_dir=output_dir,
        show=args.show,
    )

    plot_residuals(
        final_table,
        output_dir=output_dir,
        show=args.show,
    )

    # ------------------------------------------------------------------
    # Analytical strain fields using optimized center
    # ------------------------------------------------------------------

    for depth in args.depths:
        validate_depth(float(depth))

        print(f"\nComputing analytical strain field at depth {depth:g} m...")

        X, Y, fields = compute_field(
            depth,
            x0=final_x0,
            y0=final_y0,
            xmin=args.xmin,
            xmax=args.xmax,
            ymin=args.ymin,
            ymax=args.ymax,
            grid=args.grid,
        )

        basename = f"analytical_strain_field_depth_{depth:g}m".replace(".", "p")
        field_output = output_dir / f"{basename}.png"
        plot_field(
            X,
            Y,
            fields,
            depth=depth,
            x0=final_x0,
            y0=final_y0,
            levels=args.levels,
            field_scale=args.field_scale,
            field_vmax=args.field_vmax,
            strainmeter_field_vmax=args.strainmeter_field_vmax,
            field_cmap=args.field_cmap,
            annotate_comsol_points=args.annotate_comsol_points,
            output_dir=output_dir,
            show=args.show,
        )

        print(f"  saved {field_output}")
        print(f"  saved {field_output.with_suffix('.pdf')}")

    print("\n" + "=" * 78)
    print("VALIDATION COMPLETE")
    print("=" * 78)
    print(f"\nOutput directory:\n  {output_dir}")


if __name__ == "__main__":
    main()
