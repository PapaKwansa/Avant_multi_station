#!/usr/bin/env python3
"""Run the add-only fixed-parameter COMSOL-pressure/legacy-mechanics pilot."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from avant_model.verification.axisymmetric_mechanics import run_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/verification/axisymmetric_mechanics_001.json')
    parser.add_argument('--out', required=True, help='New output directory; existing directories are never overwritten')
    parser.add_argument('--min-edge-m', type=float)
    parser.add_argument('--growth', type=float)
    parser.add_argument('--xy-order', type=int)
    parser.add_argument('--z-layers', type=int)
    parser.add_argument('--meridian-deg', type=float)
    args = parser.parse_args()
    cfg, out = ROOT/args.config, ROOT/args.out
    try:
        result = run_case(cfg,out,ROOT,min_edge=args.min_edge_m,growth=args.growth,
                          xy_order=args.xy_order,z_layers=args.z_layers,meridian_deg=args.meridian_deg)
    except Exception as exc:
        print('FAILED: '+str(exc),file=sys.stderr)
        return 1
    print('Saved diagnostic: '+str(out))
    print('RMSE %.8g ns; maximum absolute residual %.8g ns' %
          (result['all_selected_states_rmse_ns'],result['max_abs_residual_ns']))
    print('Completion of this command is NOT acceptance of model accuracy; inspect the residuals and convergence.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
