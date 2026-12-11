#!/usr/bin/env python3
"""Read-only, phase-preserving COMSOL monitor sensitivity comparison.

Python >=3.9; requires NumPy and pandas. Matplotlib is needed only for plots.
This compares two COMSOL exports, NOT an analytical model or an inversion.
No smoothing, parameter fitting, time interpolation, or baseline shifts occur.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

FILES = {
    ('pressure', 'injection'): 'pressure_injection.csv',
    ('pressure', 'recovery'): 'pressure_recovery.csv',
    ('strain', 'injection'): 'shallow_strain_injection.csv',
    ('strain', 'recovery'): 'shallow_strain_recovery.csv',
}
COMPONENTS = ('RR', 'ZZ', 'PHIPHI', 'RZ')
TIME_ATOL_H = 1e-10  # roundoff matching only; never used for time interpolation
POINT = re.compile(r'Point:\s*\(\s*([-+\d.eE]+)\s*,\s*([-+\d.eE]+)\s*\)')
STRAIN = re.compile(r'Strain tensor,\s*(RR|ZZ|PHIPHI|RZ)-component\s*\(1\)')


@dataclass(frozen=True)
class MonitorTable:
    path: Path
    times_h: np.ndarray
    channels: Tuple[Tuple[str, float, float], ...]
    values: np.ndarray
    headers: Tuple[str, ...]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_channel(label: str, kind: str) -> Tuple[str, float, float]:
    point = POINT.search(label)
    if point is None:
        raise ValueError('Missing two-dimensional point coordinates: ' + label)
    r, z = map(float, point.groups())
    if not (math.isfinite(r) and math.isfinite(z)) or r < 0:
        raise ValueError('Invalid radius/elevation in: ' + label)
    if kind == 'pressure':
        if re.search(r'^Pressure\s*\(Pa\)', label.strip()) is None:
            raise ValueError('Expected absolute Pressure (Pa), not another unit/expression: ' + label)
        quantity = 'pressure'
    else:
        match = STRAIN.search(label)
        if match is None:
            raise ValueError('Expected RR/ZZ/PHIPHI/RZ tensor strain with unit (1): ' + label)
        quantity = match.group(1)
    return quantity, r, z


def read_monitor(path: Path, kind: str) -> MonitorTable:
    path = Path(path)
    if kind not in ('pressure', 'strain'):
        raise ValueError('kind must be pressure or strain')
    text = path.read_text(encoding='utf-8-sig')
    lines = text.splitlines()
    header_rows = []
    for line in lines:
        clean = line.lstrip()
        if clean.startswith('%'):
            clean = clean[1:].lstrip()
        if re.match(r'^Time\s*\(', clean):
            header_rows.append(next(csv.reader([clean])))
    if len(header_rows) != 1:
        raise ValueError('{}: expected exactly one Time header; found {}'.format(path, len(header_rows)))
    header = header_rows[0]
    unit = re.fullmatch(r'Time\s*\((h|s)\)', header[0].strip())
    if unit is None:
        raise ValueError('Time unit must explicitly be h or s')
    channels = tuple(parse_channel(label, kind) for label in header[1:])
    if len(channels) != len(set(channels)):
        raise ValueError('{}: duplicate channel keys; do not select or average duplicate blocks'.format(path))
    expected = 6 if kind == 'pressure' else 32
    if len(channels) != expected:
        raise ValueError('{}: expected {} channels; found {}'.format(path, expected, len(channels)))
    if kind == 'strain':
        points = set((r, z) for _, r, z in channels)
        if len(points) != 8 or set(channels) != set((c, r, z) for c in COMPONENTS for r, z in points):
            raise ValueError('Expected four tensor components at the same eight receivers')
    numerical = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith('%') or re.match(r'^Time\s*\(', stripped):
            continue
        numerical.append(line)
    try:
        rows = list(csv.reader(io.StringIO('\n'.join(numerical))))
        if not rows or any(len(row) != len(header) for row in rows):
            raise ValueError('Wrong data width or empty numerical table')
        array = np.asarray(rows, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError('{}: invalid numerical table: {}'.format(path, exc)) from exc
    if not np.isfinite(array).all():
        raise ValueError('{}: nonfinite numerical values'.format(path))
    times = array[:, 0] / (3600.0 if unit.group(1) == 's' else 1.0)
    if len(times) < 2 or np.any(np.diff(times) <= 0) or times[0] < 0:
        raise ValueError('{}: times must be nonnegative and strictly increasing'.format(path))
    return MonitorTable(path, times, channels, array[:, 1:], tuple(header[1:]))


def check_times(a: np.ndarray, b: np.ndarray, description: str) -> None:
    if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=TIME_ATOL_H):
        raise ValueError(description + ': saved times do not match; no interpolation is permitted')


def load_case(directory: Path, shutin_h: float, end_h: float) -> Dict:
    tables = {}
    for (kind, phase), filename in FILES.items():
        table = read_monitor(Path(directory) / filename, kind)
        expected = (0.0, shutin_h) if phase == 'injection' else (shutin_h, end_h)
        if not np.allclose(table.times_h[[0, -1]], expected, rtol=0, atol=TIME_ATOL_H):
            raise ValueError('{}: wrong phase coverage, expected {}'.format(filename, expected))
        tables[(kind, phase)] = table
    for phase in ('injection', 'recovery'):
        check_times(tables[('pressure', phase)].times_h, tables[('strain', phase)].times_h,
                    str(directory) + ' pressure/strain ' + phase)
    for kind in ('pressure', 'strain'):
        if set(tables[(kind, 'injection')].channels) != set(tables[(kind, 'recovery')].channels):
            raise ValueError(str(directory) + ': receiver channels differ across phases')
    return tables


def pair_cases(baseline: Dict, candidate: Dict) -> pd.DataFrame:
    records = []
    for kind, phase in FILES:
        a, b = baseline[(kind, phase)], candidate[(kind, phase)]
        check_times(a.times_h, b.times_h, kind + ' ' + phase)
        if set(a.channels) != set(b.channels):
            raise ValueError(kind + ' ' + phase + ': coordinates/components do not match exactly')
        lookup_b = {key: j for j, key in enumerate(b.channels)}
        factor, output_unit = (1.0, 'Pa') if kind == 'pressure' else (1e9, 'nanostrain')
        for j, key in enumerate(a.channels):
            component, r, z = key
            av, bv = a.values[:, j], b.values[:, lookup_b[key]]
            for k, time in enumerate(a.times_h):
                records.append((phase, float(time), component, r, z,
                                float(av[k]), float(bv[k]),
                                float((bv[k] - av[k]) * factor), output_unit))
    frame = pd.DataFrame(records, columns=['phase', 'time_h', 'quantity', 'r_m', 'z_m',
                                         'baseline_raw', 'candidate_raw', 'change', 'change_unit'])
    if frame.duplicated(['phase', 'time_h', 'quantity', 'r_m', 'z_m']).any():
        raise ValueError('Duplicate paired observation keys')
    return frame


def metric(group: pd.DataFrame) -> dict:
    delta = group['change'].to_numpy(dtype=float)
    integral, duration = 0.0, 0.0
    for _, channel in group.groupby(['phase', 'quantity', 'r_m', 'z_m'], sort=False):
        channel = channel.sort_values('time_h')
        t, d = channel.time_h.to_numpy(), channel.change.to_numpy()
        # Trapezoidal integration within each phase; no cross-phase bridge.
        integral += float(np.sum(np.diff(t) * (d[:-1] ** 2 + d[1:] ** 2) / 2.0))
        duration += float(t[-1] - t[0])
    worst = group.iloc[int(np.argmax(np.abs(delta)))]
    return dict(n=len(delta), mean_signed=float(np.mean(delta)),
                rmse=float(np.sqrt(np.mean(delta ** 2))),
                max_absolute=float(np.max(np.abs(delta))),
                time_weighted_rmse=math.sqrt(integral / duration),
                change_unit=str(group.change_unit.iloc[0]),
                maximum_phase=str(worst.phase), maximum_time_h=float(worst.time_h),
                maximum_r_m=float(worst.r_m), maximum_z_m=float(worst.z_m))


def make_metrics(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    totals, channels = [], []
    for quantity, q in frame.groupby('quantity', sort=True):
        totals.append(dict(quantity=quantity, phase='all', **metric(q)))
        for phase, group in q.groupby('phase', sort=True):
            totals.append(dict(quantity=quantity, phase=phase, **metric(group)))
            for (r, z), ch in group.groupby(['r_m', 'z_m'], sort=True):
                channels.append(dict(quantity=quantity, phase=phase, r_m=r, z_m=z, **metric(ch)))
    return pd.DataFrame(totals), pd.DataFrame(channels)


def handoffs(tables: Dict, case_name: str) -> List[dict]:
    output = []
    for kind in ('pressure', 'strain'):
        a, b = tables[(kind, 'injection')], tables[(kind, 'recovery')]
        index_b = {key: j for j, key in enumerate(b.channels)}
        scale, unit = (1.0, 'Pa') if kind == 'pressure' else (1e9, 'nanostrain')
        for j, (quantity, r, z) in enumerate(a.channels):
            start = float(b.values[0, index_b[(quantity, r, z)]])
            end = float(a.values[-1, j])
            output.append(dict(case=case_name, quantity=quantity, r_m=r, z_m=z,
                               injection_end_raw=end, recovery_start_raw=start,
                               recovery_minus_injection=(start - end) * scale, change_unit=unit))
    return output


def make_plots(frame: pd.DataFrame, folder: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir()
    for quantity, group in frame.groupby('quantity', sort=True):
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        for (r, z), channel in group.groupby(['r_m', 'z_m'], sort=True):
            ordered = channel.assign(phase_order=channel.phase.map({'injection': 0, 'recovery': 1}))
            ordered = ordered.sort_values(['time_h', 'phase_order'])
            ax.plot(ordered.time_h, ordered.change, label='r = {:g} m'.format(r), linewidth=1.2)
        ax.axhline(0, linestyle=':', linewidth=1)
        ax.axvline(float(frame[frame.phase == 'recovery'].time_h.min()), linestyle='--', linewidth=1)
        ax.set(xlabel='Time (h)', ylabel='Candidate - baseline ({})'.format(group.change_unit.iloc[0]),
               title='COMSOL monitor sensitivity: ' + quantity)
        ax.grid(alpha=0.2)
        ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / (quantity.lower() + '_change.png'), dpi=600, bbox_inches='tight')
        fig.savefig(folder / (quantity.lower() + '_change.svg'), bbox_inches='tight')
        plt.close(fig)


def git_info() -> dict:
    values = {}
    for key, command in [('commit', ['git', 'rev-parse', 'HEAD']),
                         ('status', ['git', 'status', '--short', '--untracked-files=normal'])]:
        try:
            values[key] = subprocess.check_output(command, stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            values[key] = None
    return values


def run(baseline_dir: Path, candidate_dir: Path, out: Path,
        no_plots: bool = False, shutin_h: float = 19.0, end_h: float = 96.0) -> dict:
    if not (0 < shutin_h < end_h):
        raise ValueError('Require 0 < shutin_h < end_h')
    out = Path(out)
    if out.exists():
        raise FileExistsError('Refusing to overwrite existing output: ' + str(out))
    baseline, candidate = load_case(baseline_dir, shutin_h, end_h), load_case(candidate_dir, shutin_h, end_h)
    pairs = pair_cases(baseline, candidate)
    totals, channels = make_metrics(pairs)
    warnings = []
    if not np.any(pairs.change.to_numpy()):
        warnings.append('All paired values are numerically identical. Verify reevaluation and source provenance; '
                        'this alone does not prove that the new solve was exported.')
    inputs = []
    for key, filename in FILES.items():
        a, b = baseline[key], candidate[key]
        ha, hb = sha256(a.path), sha256(b.path)
        inputs.append(dict(filename=filename, baseline_path=str(a.path.resolve()),
                           candidate_path=str(b.path.resolve()), baseline_sha256=ha, candidate_sha256=hb,
                           identical_bytes=(ha == hb), n_times=len(a.times_h), n_channels=len(a.channels)))
        if ha == hb:
            warnings.append(filename + ': baseline and candidate are byte-for-byte identical.')
    manifest = dict(status='completed_monitor_sensitivity_diagnostic',
                    scope='COMSOL candidate minus COMSOL baseline; not analytical validation or inversion',
                    units={'pressure_raw': 'Pa', 'strain_raw': '1', 'strain_change': 'nanostrain', 'time': 'h'},
                    operation='Exact channel matching; times agree within 1e-10 h; no time interpolation',
                    baseline_shifting=False, phase_handoff_policy='both 19-hour states retained; never averaged',
                    observation_count=len(pairs), inputs=inputs, warnings=warnings,
                    script_sha256=sha256(Path(__file__)), python=sys.version,
                    numpy=np.__version__, pandas=pd.__version__, platform=platform.platform(), git=git_info(),
                    limitations=['CSV contents cannot establish active solver settings; retain model/configuration provenance.',
                                 'No automatic scientific acceptance threshold is applied.',
                                 'Spatial coordinates match their CSV header labels; retain exact model receiver metadata.',
                                 'Raw pressure differences are Pa; no hydrostatic subtraction is needed to compare identical coordinates.'])
    out.mkdir(parents=True)
    pairs.to_csv(out / 'paired_monitor_changes.csv', index=False, float_format='%.17g')
    totals.to_csv(out / 'metrics_by_quantity_and_phase.csv', index=False, float_format='%.17g')
    channels.to_csv(out / 'metrics_by_channel.csv', index=False, float_format='%.17g')
    pd.DataFrame(handoffs(baseline, 'baseline') + handoffs(candidate, 'candidate')).to_csv(
        out / 'handoff_comparison.csv', index=False, float_format='%.17g')
    if not no_plots:
        make_plots(pairs, out / 'figures')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# COMSOL monitor sensitivity', '',
             'Status: completed diagnostic; no convergence or inversion acceptance is asserted.', '',
             'Difference = candidate minus baseline. Raw strains and both phase endpoints are preserved.', '',
             '| Quantity | Phase | N | RMS change | Maximum absolute change | Time-weighted RMS | Unit |',
             '|---|---|---:|---:|---:|---:|---|']
    for row in totals.to_dict('records'):
        lines.append('| {quantity} | {phase} | {n} | {rmse:.9g} | {max_absolute:.9g} | '
                     '{time_weighted_rmse:.9g} | {change_unit} |'.format(**row))
    lines += ['', '## Interpretation', '',
              'These metrics measure sensitivity to the candidate calculation. They are not errors against an exact answer.',
              'Record both runs\' actual solver controls and verify the intended physical/mesh equivalence before attribution.',
              'Time-weighted RMS integrates squared differences separately within each phase and uses equal channel weights.',
              'The pressure-storage field and analytical kernel are not run by this script.', '', '## Warnings', '']
    lines += warnings or ['None from the file-level comparisons. This does not certify source provenance.']
    (out / 'SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True, help='Folder containing four baseline monitor CSVs')
    parser.add_argument('--candidate', type=Path, required=True, help='Folder containing four candidate monitor CSVs')
    parser.add_argument('--out', type=Path, required=True, help='New output folder; existing folders are never overwritten')
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--shutin-h', type=float, default=19.0)
    parser.add_argument('--end-h', type=float, default=96.0)
    args = parser.parse_args()
    try:
        result = run(args.baseline, args.candidate, args.out, args.no_plots, args.shutin_h, args.end_h)
    except (OSError, ValueError) as exc:
        parser.exit(2, 'ERROR: {}\n'.format(exc))
    print('Saved:', args.out.resolve())
    print('Paired monitor values:', result['observation_count'])
    for warning in result['warnings']:
        print('NOTICE:', warning)
    print('Inspect SUMMARY.md. This command does not certify model accuracy.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
