#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Validate the AVANT analytical forward model against the COMSOL 6.4
steady-state point-strain benchmark.

The script:

1. uses the production AVANT forward model unchanged;
2. evaluates the supplied COMSOL geometry and material properties;
3. compares all 32 COMSOL point-strain observations against the
   analytical solution;
4. optionally optimizes ONLY x0_prime and y0_prime;
5. writes pointwise/component-wise validation statistics;
6. produces publication-quality analytical plan-view strain fields
   at user-specified physical depths.

COMSOL benchmark
----------------
E       = 8 GPa
alpha   = 0.7
nu      = 0.25
h       = 520 m
2a      = 380 m
2b      = 650 m
2c      = 5 m
x0      = 45 m
y0      = 170 m
pressure= 1 MPa
theta   = 15 degrees clockwise

Therefore the analytical semi-dimensions are

    a = 190 m
    b = 325 m
    c = 2.5 m

The COMSOL point file contains strain multiplied by 1e9, so the
comparison is performed in nanostrain.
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
# Fixed COMSOL benchmark
# ============================================================================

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


# ============================================================================
# COMSOL point locations
# ============================================================================

# The uploaded COMSOL table contains two groups of four points.
#
# Ordering within each component:
#
# P01 = ( 250,  433, 490)
# P02 = ( 250, -433, 490)
# P03 = (-500,    0, 490)
# P04 = (  20,    0, 490)
#
# P05 = ( 250,    0, 490)
# P06 = (-125, -217, 490)
# P07 = (-125,  217, 490)
# P08 = ( -20,    0, 490)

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
    ]
)

X_POINTS = np.array(
    [
        250.0,
        250.0,
        -500.0,
        20.0,
        250.0,
        -125.0,
        -125.0,
        -20.0,
    ]
)

Y_POINTS = np.array(
    [
        433.0,
        -433.0,
        0.0,
        0.0,
        0.0,
        -217.0,
        217.0,
        0.0,
    ]
)

Z_POINTS = np.full(
    8,
    490.0,
    dtype=float,
)


# ============================================================================
# COMSOL observed values [nanostrain]
# ============================================================================

# These are read directly from the uploaded COMSOL table.
#
# First 16:
#   eXX P01:P04
#   eYY P01:P04
#   eZZ P01:P04
#   eXY P01:P04
#
# Second 16:
#   eXX P05:P08
#   eYY P05:P08
#   eZZ P05:P08
#   eXY P05:P08

COMSOL_EXX = np.array(
    [
        73.63700587446147,
        38.177622269176545,
        -20.711926992788396,
        113.76548439866951,
        73.68699639978034,
        72.2738128110553,
        83.66388216515473,
        110.22035848560935,
    ]
)

COMSOL_EYY = np.array(
    [
        53.693636098227984,
        -10.78217997852442,
        42.129699867226186,
        83.3798702278945,
        70.58857207273256,
        38.57649604403331,
        79.55613039789043,
        83.35785707292456,
    ]
)

COMSOL_EZZ = np.array(
    [
        -43.324471757987354,
        -8.81509028216544,
        -6.798327638113172,
        -67.56153293333608,
        -48.83583100867057,
        -37.607872661611545,
        -55.43465575856836,
        -66.29445366251169,
    ]
)

COMSOL_EXY = np.array(
    [
        -23.588311335427274,
        25.459857209160585,
        -11.84176208553133,
        -8.408355567958079,
        8.56768518146568,
        -23.417601686797905,
        1.5589895913234326,
        -10.868336660671023,
    ]
)


OBSERVED = {
    "eXX": COMSOL_EXX,
    "eYY": COMSOL_EYY,
    "eZZ": COMSOL_EZZ,
    "eXY": COMSOL_EXY,
}


# ============================================================================
# CLI
# ============================================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Validate the production AVANT analytical forward model "
            "against the COMSOL steady-state point benchmark."
        )
    )

    parser.add_argument(
        "--x0",
        type=float,
        default=REFERENCE_X0,
        help="Initial/reference x0_prime [m]. Default: 45.",
    )

    parser.add_argument(
        "--y0",
        type=float,
        default=REFERENCE_Y0,
        help="Initial/reference y0_prime [m]. Default: 170.",
    )

    parser.add_argument(
        "--fit-center",
        action="store_true",
        help=(
            "Optimize only x0_prime and y0_prime against the 32 "
            "COMSOL point-strain observations."
        ),
    )

    parser.add_argument(
        "--center-bound",
        type=float,
        default=500.0,
        help=(
            "Half-width [m] of the x0/y0 optimization bounds around "
            "the supplied initial center. Default: 500."
        ),
    )

    parser.add_argument(
        "--depths",
        type=float,
        nargs="+",
        default=[490.0, 40.0],
        help=(
            "Physical depths [m, positive downward] for plan-view "
            "analytical strain fields. Default: 490 40."
        ),
    )

    parser.add_argument(
        "--xmin",
        type=float,
        default=-700.0,
    )

    parser.add_argument(
        "--xmax",
        type=float,
        default=700.0,
    )

    parser.add_argument(
        "--ymin",
        type=float,
        default=-700.0,
    )

    parser.add_argument(
        "--ymax",
        type=float,
        default=700.0,
    )

    parser.add_argument(
        "--grid",
        type=int,
        default=161,
        help="Contour grid points per direction. Default: 161.",
    )

    parser.add_argument(
        "--levels",
        type=int,
        default=31,
        help="Filled-contour levels. Default: 31.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/validation/comsol_steady"
        ),
    )

    parser.add_argument(
        "--show",
        action="store_true",
    )

    return parser.parse_args()


# ============================================================================
# Production forward-model wrapper
# ============================================================================

def run_steady_forward(
    x,
    y,
    z,
    *,
    x0,
    y0,
    names,
):
    """
    Evaluate the existing production forward model at exactly 1 MPa.

    The production pressure history reaches pmax exactly at t=tpeak.
    Therefore a one-time-point evaluation with

        time  = [1]
        tpeak = 1
        pmax  = 1 MPa

    evaluates the analytical model at the desired steady pressure
    without modifying the production forward model.
    """

    x = np.asarray(
        x,
        dtype=float,
    ).ravel()

    y = np.asarray(
        y,
        dtype=float,
    ).ravel()

    z = np.asarray(
        z,
        dtype=float,
    ).ravel()

    names = np.asarray(
        names,
        dtype=str,
    ).ravel()

    if not (
        x.size
        == y.size
        == z.size
        == names.size
    ):
        raise ValueError(
            "x, y, z, and names must have equal lengths."
        )

    df = forward_model_multi_station(
        pmax=PRESSURE,
        tpeak=1.0,
        d=0.0,
        time=np.array(
            [1.0],
            dtype=float,
        ),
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

    prediction = {}

    for component in (
        "eXX",
        "eYY",
        "eZZ",
        "eXY",
    ):

        values = []

        for name in names:

            column = (
                f"{component}_{name}"
            )

            if column not in df.columns:
                raise RuntimeError(
                    "Production forward model did not return "
                    f"expected column: {column}\n"
                    f"Available columns: {list(df.columns)}"
                )

            values.append(
                float(
                    df[column].iloc[0]
                )
            )

        prediction[
            component
        ] = np.asarray(
            values,
            dtype=float,
        )

    return prediction


# ============================================================================
# Residual vector
# ============================================================================

def residual_vector(
    center,
):
    x0, y0 = center

    predicted = run_steady_forward(
        X_POINTS,
        Y_POINTS,
        Z_POINTS,
        x0=x0,
        y0=y0,
        names=POINT_NAMES,
    )

    residuals = []

    for component in (
        "eXX",
        "eYY",
        "eZZ",
        "eXY",
    ):
        residuals.append(
            OBSERVED[component]
            - predicted[component]
        )

    return np.concatenate(
        residuals
    )


# ============================================================================
# Metrics
# ============================================================================

def metrics(
    observed,
    predicted,
):

    observed = np.asarray(
        observed,
        dtype=float,
    )

    predicted = np.asarray(
        predicted,
        dtype=float,
    )

    residual = (
        observed
        - predicted
    )

    rmse = float(
        np.sqrt(
            np.mean(
                residual ** 2
            )
        )
    )

    mae = float(
        np.mean(
            np.abs(
                residual
            )
        )
    )

    bias = float(
        np.mean(
            residual
        )
    )

    max_abs = float(
        np.max(
            np.abs(
                residual
            )
        )
    )

    ss_res = float(
        np.sum(
            residual ** 2
        )
    )

    ss_tot = float(
        np.sum(
            (
                observed
                - np.mean(observed)
            ) ** 2
        )
    )

    if ss_tot > 0.0:
        r2 = float(
            1.0
            - ss_res / ss_tot
        )
    else:
        r2 = np.nan

    return {
        "rmse_nstrain": rmse,
        "mae_nstrain": mae,
        "bias_observed_minus_model_nstrain": bias,
        "max_abs_residual_nstrain": max_abs,
        "r2": r2,
    }


# ============================================================================
# Validation table
# ============================================================================

def build_validation_table(
    prediction,
):

    records = []

    for component in (
        "eXX",
        "eYY",
        "eZZ",
        "eXY",
    ):

        for index, name in enumerate(
            POINT_NAMES
        ):

            observed = float(
                OBSERVED[
                    component
                ][index]
            )

            predicted = float(
                prediction[
                    component
                ][index]
            )

            records.append(
                {
                    "point": name,
                    "x_m": X_POINTS[index],
                    "y_m": Y_POINTS[index],
                    "z_m": Z_POINTS[index],
                    "component": component,
                    "comsol_nstrain": observed,
                    "analytical_nstrain": predicted,
                    "residual_comsol_minus_analytical_nstrain": (
                        observed
                        - predicted
                    ),
                    "absolute_residual_nstrain": abs(
                        observed
                        - predicted
                    ),
                }
            )

    return pd.DataFrame(
        records
    )


# ============================================================================
# Contour calculation
# ============================================================================

def compute_field(
    depth,
    *,
    x0,
    y0,
    xmin,
    xmax,
    ymin,
    ymax,
    grid,
):

    if depth <= 0.0:
        raise ValueError(
            "The analytical contour validation should not be "
            "evaluated at z=0. Supply a positive subsurface depth."
        )

    x_values = np.linspace(
        xmin,
        xmax,
        grid,
    )

    y_values = np.linspace(
        ymin,
        ymax,
        grid,
    )

    X, Y = np.meshgrid(
        x_values,
        y_values,
    )

    x_flat = X.ravel()
    y_flat = Y.ravel()

    z_flat = np.full(
        x_flat.size,
        float(depth),
        dtype=float,
    )

    names = np.array(
        [
            f"G{i:05d}"
            for i in range(
                x_flat.size
            )
        ]
    )

    prediction = run_steady_forward(
        x_flat,
        y_flat,
        z_flat,
        x0=x0,
        y0=y0,
        names=names,
    )

    fields = {
        component: prediction[
            component
        ].reshape(
            X.shape
        )
        for component in (
            "eXX",
            "eYY",
            "eZZ",
            "eXY",
        )
    }

    return X, Y, fields


# ============================================================================
# Lens footprint
# ============================================================================

def lens_footprint(
    x0,
    y0,
):

    # Rectangle in local inclusion coordinates.
    corners = np.array(
        [
            [-A, -B],
            [ A, -B],
            [ A,  B],
            [-A,  B],
            [-A, -B],
        ],
        dtype=float,
    )

    theta = np.deg2rad(
        THETA_DEG
    )

    # Convert local inclusion coordinates to global coordinates.
    #
    # This follows the inverse of the production primed->unprimed
    # transformation for the displayed footprint.
    rotation = np.array(
        [
            [
                np.cos(theta),
                np.sin(theta),
            ],
            [
                -np.sin(theta),
                np.cos(theta),
            ],
        ]
    )

    global_xy = (
        corners
        @ rotation
    )

    global_xy[:, 0] += x0
    global_xy[:, 1] += y0

    return global_xy


# ============================================================================
# Publication-quality field plot
# ============================================================================

def plot_field(
    X,
    Y,
    fields,
    *,
    depth,
    x0,
    y0,
    levels,
    output_dir,
    show,
):

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 16,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "axes.labelweight": "bold",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(
            13.5,
            11.0,
        ),
        constrained_layout=True,
    )

    labels = {
        "eXX": r"$\epsilon_{xx}$",
        "eYY": r"$\epsilon_{yy}$",
        "eZZ": r"$\epsilon_{zz}$",
        "eXY": r"$\epsilon_{xy}$",
    }

    footprint = lens_footprint(
        x0,
        y0,
    )

    for ax, component in zip(
        axes.flat,
        (
            "eXX",
            "eYY",
            "eZZ",
            "eXY",
        ),
    ):

        field = fields[
            component
        ]

        vmax = float(
            np.nanmax(
                np.abs(
                    field
                )
            )
        )

        if not np.isfinite(vmax):
            raise RuntimeError(
                f"Non-finite {component} contour field."
            )

        if vmax == 0.0:
            vmax = 1.0

        contour_levels = np.linspace(
            -vmax,
            vmax,
            levels,
        )

        contour = ax.contourf(
            X,
            Y,
            field,
            levels=contour_levels,
            cmap="RdBu_r",
            extend="both",
        )

        cbar = fig.colorbar(
            contour,
            ax=ax,
            shrink=0.90,
        )

        cbar.set_label(
            "Nanostrain",
            fontweight="bold",
        )

        ax.plot(
            footprint[:, 0],
            footprint[:, 1],
            "--",
            linewidth=1.8,
            color="black",
            label="Lens footprint",
        )

        ax.plot(
            x0,
            y0,
            marker="+",
            markersize=14,
            markeredgewidth=2.2,
            color="black",
        )

        # Plot COMSOL benchmark points when plotting the z=490 slice.
        if np.isclose(
            depth,
            490.0,
        ):
            ax.scatter(
                X_POINTS,
                Y_POINTS,
                s=30,
                facecolors="cyan",
                edgecolors="black",
                linewidths=0.6,
                zorder=10,
            )

        ax.set_title(
            labels[
                component
            ]
        )

        ax.set_xlabel(
            "x (m)"
        )

        ax.set_ylabel(
            "y (m)"
        )

        ax.set_aspect(
            "equal",
            adjustable="box",
        )

        ax.grid(
            alpha=0.18
        )

    fig.suptitle(
        (
            "AVANT analytical steady-state strain field "
            f"at depth {depth:g} m"
        ),
        fontsize=20,
        fontweight="bold",
    )

    parameter_text = (
        rf"$a={A:g}$ m, "
        rf"$b={B:g}$ m, "
        rf"$c={C:g}$ m, "
        rf"$h={H:g}$ m, "
        rf"$\theta={THETA_DEG:g}^\circ$, "
        rf"$x'_0={x0:.2f}$ m, "
        rf"$y'_0={y0:.2f}$ m"
        "\n"
        rf"$P={PRESSURE:.2e}$ Pa, "
        rf"$E={E:.2e}$ Pa, "
        rf"$\nu={NU:g}$, "
        rf"$\alpha={ALPHA:g}$"
    )

    fig.text(
        0.5,
        0.005,
        parameter_text,
        ha="center",
        va="bottom",
        fontsize=11,
    )

    basename = (
        f"analytical_strain_field_depth_{depth:g}m"
        .replace(
            ".",
            "p",
        )
    )

    png_path = (
        output_dir
        / f"{basename}.png"
    )

    pdf_path = (
        output_dir
        / f"{basename}.pdf"
    )

    fig.savefig(
        png_path,
        dpi=500,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(
        fig
    )

    return (
        png_path,
        pdf_path,
    )


# ============================================================================
# Observed-vs-analytical point comparison
# ============================================================================

def plot_point_comparison(
    table,
    *,
    output_dir,
    show,
):

    components = (
        "eXX",
        "eYY",
        "eZZ",
        "eXY",
    )

    labels = {
        "eXX": r"$\epsilon_{xx}$",
        "eYY": r"$\epsilon_{yy}$",
        "eZZ": r"$\epsilon_{zz}$",
        "eXY": r"$\epsilon_{xy}$",
    }

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(
            13,
            9,
        ),
        constrained_layout=True,
    )

    for ax, component in zip(
        axes.flat,
        components,
    ):

        subset = table[
            table[
                "component"
            ]
            == component
        ].copy()

        index = np.arange(
            len(
                subset
            )
        )

        ax.plot(
            index,
            subset[
                "comsol_nstrain"
            ],
            "o-",
            linewidth=2.0,
            markersize=6,
            label="COMSOL 6.4",
        )

        ax.plot(
            index,
            subset[
                "analytical_nstrain"
            ],
            "s--",
            linewidth=2.0,
            markersize=5,
            label="Analytical",
        )

        ax.axhline(
            0.0,
            linewidth=0.8,
            color="black",
        )

        ax.set_xticks(
            index
        )

        ax.set_xticklabels(
            subset[
                "point"
            ]
        )

        ax.set_title(
            labels[
                component
            ],
            fontweight="bold",
            fontsize=16,
        )

        ax.set_ylabel(
            "Strain (nε)",
            fontweight="bold",
        )

        ax.grid(
            alpha=0.2
        )

    handles, legend_labels = (
        axes.flat[0]
        .get_legend_handles_labels()
    )

    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=12,
    )

    fig.suptitle(
        "COMSOL vs analytical steady-state point strains",
        fontsize=20,
        fontweight="bold",
    )

    fig.savefig(
        output_dir
        / "comsol_vs_analytical_points.png",
        dpi=500,
        bbox_inches="tight",
    )

    fig.savefig(
        output_dir
        / "comsol_vs_analytical_points.pdf",
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(
        fig
    )


# ============================================================================
# Main
# ============================================================================

def main():

    args = parse_args()

    output_dir = (
        args.output_dir.resolve()
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=" * 78
    )

    print(
        "AVANT / COMSOL STEADY-STATE FORWARD-MODEL VALIDATION"
    )

    print(
        "=" * 78
    )

    print(
        "\nFixed benchmark parameters"
    )

    print(
        f"  E          = {E:.6g} Pa"
    )

    print(
        f"  alpha      = {ALPHA}"
    )

    print(
        f"  nu         = {NU}"
    )

    print(
        f"  pressure   = {PRESSURE:.6g} Pa"
    )

    print(
        f"  h          = {H} m"
    )

    print(
        f"  a          = {A} m  (2a = {2*A} m)"
    )

    print(
        f"  b          = {B} m  (2b = {2*B} m)"
    )

    print(
        f"  c          = {C} m  (2c = {2*C} m)"
    )

    print(
        f"  theta      = {THETA_DEG} deg clockwise"
    )

    print(
        f"  supplied center = ({args.x0}, {args.y0}) m"
    )

    # ------------------------------------------------------------------
    # Supplied-center calculation
    # ------------------------------------------------------------------

    supplied_prediction = (
        run_steady_forward(
            X_POINTS,
            Y_POINTS,
            Z_POINTS,
            x0=args.x0,
            y0=args.y0,
            names=POINT_NAMES,
        )
    )

    supplied_table = (
        build_validation_table(
            supplied_prediction
        )
    )

    supplied_table.to_csv(
        output_dir
        / "point_comparison_supplied_center.csv",
        index=False,
    )

    supplied_metrics = {}

    print(
        "\nSupplied-center comparison"
    )

    for component in (
        "eXX",
        "eYY",
        "eZZ",
        "eXY",
    ):

        component_metrics = metrics(
            OBSERVED[
                component
            ],
            supplied_prediction[
                component
            ],
        )

        supplied_metrics[
            component
        ] = component_metrics

        print(
            f"  {component}: "
            f"RMSE={component_metrics['rmse_nstrain']:.4f} nstrain, "
            f"MAE={component_metrics['mae_nstrain']:.4f} nstrain, "
            f"bias={component_metrics['bias_observed_minus_model_nstrain']:.4f}"
        )

    supplied_all_observed = np.concatenate(
        [
            OBSERVED[c]
            for c in (
                "eXX",
                "eYY",
                "eZZ",
                "eXY",
            )
        ]
    )

    supplied_all_predicted = np.concatenate(
        [
            supplied_prediction[c]
            for c in (
                "eXX",
                "eYY",
                "eZZ",
                "eXY",
            )
        ]
    )

    supplied_metrics[
        "overall"
    ] = metrics(
        supplied_all_observed,
        supplied_all_predicted,
    )

    # ------------------------------------------------------------------
    # Optional center-only optimization
    # ------------------------------------------------------------------

    final_x0 = float(
        args.x0
    )

    final_y0 = float(
        args.y0
    )

    optimization_record = None

    if args.fit_center:

        print(
            "\nCenter-only least-squares optimization"
        )

        bound = float(
            args.center_bound
        )

        result = least_squares(
            residual_vector,
            x0=np.array(
                [
                    args.x0,
                    args.y0,
                ],
                dtype=float,
            ),
            bounds=(
                np.array(
                    [
                        args.x0 - bound,
                        args.y0 - bound,
                    ]
                ),
                np.array(
                    [
                        args.x0 + bound,
                        args.y0 + bound,
                    ]
                ),
            ),
            x_scale="jac",
            verbose=1,
        )

        final_x0 = float(
            result.x[0]
        )

        final_y0 = float(
            result.x[1]
        )

        optimization_record = {
            "success": bool(
                result.success
            ),
            "message": str(
                result.message
            ),
            "nfev": int(
                result.nfev
            ),
            "cost": float(
                result.cost
            ),
            "x0_prime_m": final_x0,
            "y0_prime_m": final_y0,
        }

        print(
            f"\n  fitted x0_prime = {final_x0:.6f} m"
        )

        print(
            f"  fitted y0_prime = {final_y0:.6f} m"
        )

        print(
            f"  shift from supplied center = "
            f"({final_x0 - args.x0:+.6f}, "
            f"{final_y0 - args.y0:+.6f}) m"
        )

    # ------------------------------------------------------------------
    # Final comparison
    # ------------------------------------------------------------------

    final_prediction = (
        run_steady_forward(
            X_POINTS,
            Y_POINTS,
            Z_POINTS,
            x0=final_x0,
            y0=final_y0,
            names=POINT_NAMES,
        )
    )

    final_table = (
        build_validation_table(
            final_prediction
        )
    )

    final_table.to_csv(
        output_dir
        / "point_comparison_final.csv",
        index=False,
    )

    final_metrics = {}

    print(
        "\nFinal pointwise comparison"
    )

    for component in (
        "eXX",
        "eYY",
        "eZZ",
        "eXY",
    ):

        component_metrics = metrics(
            OBSERVED[
                component
            ],
            final_prediction[
                component
            ],
        )

        final_metrics[
            component
        ] = component_metrics

        print(
            f"  {component}: "
            f"RMSE={component_metrics['rmse_nstrain']:.4f} nstrain, "
            f"MAE={component_metrics['mae_nstrain']:.4f} nstrain, "
            f"bias={component_metrics['bias_observed_minus_model_nstrain']:.4f}, "
            f"R2={component_metrics['r2']:.4f}"
        )

    all_observed = np.concatenate(
        [
            OBSERVED[c]
            for c in (
                "eXX",
                "eYY",
                "eZZ",
                "eXY",
            )
        ]
    )

    all_predicted = np.concatenate(
        [
            final_prediction[c]
            for c in (
                "eXX",
                "eYY",
                "eZZ",
                "eXY",
            )
        ]
    )

    final_metrics[
        "overall"
    ] = metrics(
        all_observed,
        all_predicted,
    )

    print(
        "\nOverall"
    )

    print(
        f"  RMSE = "
        f"{final_metrics['overall']['rmse_nstrain']:.6f} nstrain"
    )

    print(
        f"  MAE  = "
        f"{final_metrics['overall']['mae_nstrain']:.6f} nstrain"
    )

    print(
        f"  bias = "
        f"{final_metrics['overall']['bias_observed_minus_model_nstrain']:.6f} nstrain"
    )

    print(
        f"  R2   = "
        f"{final_metrics['overall']['r2']:.6f}"
    )

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------

    report = {
        "benchmark": {
            "E_Pa": E,
            "alpha": ALPHA,
            "nu": NU,
            "pressure_Pa": PRESSURE,
            "h_m": H,
            "a_m": A,
            "b_m": B,
            "c_m": C,
            "full_EW_dimension_m": 2.0 * A,
            "full_NS_dimension_m": 2.0 * B,
            "full_thickness_m": 2.0 * C,
            "theta_deg_clockwise": THETA_DEG,
            "supplied_x0_prime_m": float(
                args.x0
            ),
            "supplied_y0_prime_m": float(
                args.y0
            ),
        },
        "supplied_center_metrics": supplied_metrics,
        "center_optimization": optimization_record,
        "final_center": {
            "x0_prime_m": final_x0,
            "y0_prime_m": final_y0,
        },
        "final_metrics": final_metrics,
    }

    with open(
        output_dir
        / "validation_summary.json",
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            report,
            handle,
            indent=2,
        )

    # ------------------------------------------------------------------
    # Point comparison plot
    # ------------------------------------------------------------------

    plot_point_comparison(
        final_table,
        output_dir=output_dir,
        show=args.show,
    )

    # ------------------------------------------------------------------
    # Contour fields
    # ------------------------------------------------------------------

    for depth in args.depths:

        print(
            f"\nComputing analytical field at depth {depth:g} m..."
        )

        X, Y, fields = (
            compute_field(
                depth,
                x0=final_x0,
                y0=final_y0,
                xmin=args.xmin,
                xmax=args.xmax,
                ymin=args.ymin,
                ymax=args.ymax,
                grid=args.grid,
            )
        )

        png_path, pdf_path = (
            plot_field(
                X,
                Y,
                fields,
                depth=depth,
                x0=final_x0,
                y0=final_y0,
                levels=args.levels,
                output_dir=output_dir,
                show=args.show,
            )
        )

        print(
            f"  saved {png_path}"
        )

        print(
            f"  saved {pdf_path}"
        )

    print(
        "\n"
        + "=" * 78
    )

    print(
        "VALIDATION COMPLETE"
    )

    print(
        "=" * 78
    )

    print(
        f"\nOutput directory:\n  {output_dir}"
    )


if __name__ == "__main__":
    main()