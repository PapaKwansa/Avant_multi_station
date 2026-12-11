"""COMSOL axisymmetric pressure -> legacy cuboid -> shallow ZZ verification.

Python >=3.9. No inverse fitting, baseline shift, time interpolation, kernel edit,
quadrant substitution, or extrapolation inside the hydraulic support. The pilot
compares vertical normal strain only. All receivers may be sampled on one
meridian because the reference problem is axisymmetric; discrete tile rotation
sensitivity must still be assessed. The tensor contraction calls the ORIGINAL
multi_station_strain.strain for each cuboid and receiver.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

EXPECTED_KERNEL_BLOB = '72abc30ad6ec9af972090592b04e2ab6373e132e'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def git_blob(path):
    data = Path(path).read_bytes().replace(b'\r\n', b'\n')
    return hashlib.sha1(b'blob ' + str(len(data)).encode('ascii') + b'\0' + data).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_rows(path, rows, columns=None):
    if not rows and columns is None:
        raise ValueError('CSV requires rows or explicit columns')
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_comsol_csv(path):
    """Preserve native headers (including duplicate labels), then parse finite data."""
    header, metadata, rows = None, [], []
    with Path(path).open('r', encoding='utf-8-sig', newline='') as stream:
        for fields in csv.reader(stream):
            if not fields or not any(s.strip() for s in fields):
                continue
            if fields[0].lstrip().startswith('%'):
                normalized = fields[0].lstrip()[1:].strip()
                if normalized.startswith('Time') or (normalized == 'R' and len(fields) > 1):
                    if header is not None:
                        raise ValueError('Multiple data headers in ' + str(path))
                    header = [normalized] + [s.strip() for s in fields[1:]]
                else:
                    metadata.append(fields)
                continue
            if header is None:
                raise ValueError('Data encountered before native COMSOL header')
            if len(fields) != len(header):
                raise ValueError('Ragged data row in ' + str(path))
            rows.append([float(x) for x in fields])
    data = np.asarray(rows, dtype=np.float64)
    if header is None or data.ndim != 2 or not len(data) or not np.isfinite(data).all():
        raise ValueError('Missing, nonfinite, or empty data in ' + str(path))
    if len(set(header)) != len(header):
        raise ValueError('Duplicate headers: do not automatically deduplicate ' + str(path))
    return header, data, metadata


def time_index(times, requested_h, tolerance_h=1e-9):
    matches = np.flatnonzero(np.abs(np.asarray(times) - requested_h) <= tolerance_h)
    if len(matches) != 1:
        raise ValueError('Expected exactly one saved time %.12g h; found %d' % (requested_h, len(matches)))
    return int(matches[0])


@dataclass
class PressureField:
    coordinates_rz_m: np.ndarray
    times_h: np.ndarray
    values_pa: np.ndarray
    path: str
    time_unit_origin: str

    @classmethod
    def read(cls, path, time_unit):
        if time_unit != 'h':
            raise ValueError('Native export has no explicit time unit; this case requires declared hours')
        header, data, meta = read_comsol_csv(path)
        if header[:2] != ['R', 'Z']:
            raise ValueError('Expected the native axisymmetric R,Z coordinate columns')
        if not any(len(row) > 1 and row[0].strip() == '% Length unit' and row[1].strip() == 'm' for row in meta):
            raise ValueError('Field length unit must be explicitly metres')
        matches = [re.fullmatch(r'vf_dp \(Pa\) @ t=([+\-0-9.eE]+)', label) for label in header[2:]]
        if not matches or any(m is None for m in matches):
            raise ValueError('Expected vf_dp (Pa) pressure-change time columns')
        times = np.array([float(m.group(1)) for m in matches])
        if np.any(np.diff(times) <= 0):
            raise ValueError('Field times must be unique and strictly increasing')
        xy = data[:, :2].copy()
        if len(np.unique(xy, axis=0)) != len(xy):
            raise ValueError('Duplicate field coordinates need an explicit reconciliation policy')
        if np.any(xy[:, 0] < 0):
            raise ValueError('Negative radial coordinate')
        return cls(xy, times, data[:, 2:].copy(), str(path),
                   'Hours explicitly declared by case config and cross-checked against monitor exports')


class LinearFieldSampler:
    """Physical-coordinate, piecewise-linear reconstruction of exported samples.

    This is NOT COMSOL's original FE interpolant. It is checked against point
    monitors, and mapping quadrature is tested separately from mechanical tiles.
    """
    def __init__(self, field):
        self.field = field
        self.tri = Delaunay(field.coordinates_rz_m)

    def stencil(self, points_rz):
        points = np.asarray(points_rz, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError('Sampling points must have finite shape (n,2)')
        simplex = self.tri.find_simplex(points, tol=1e-10)
        if np.any(simplex < 0):
            bad = points[simplex < 0][:3].tolist()
            raise ValueError('No extrapolation inside source: queries outside field hull ' + str(bad))
        transform = self.tri.transform[simplex]
        first = np.einsum('nij,nj->ni', transform[:, :2, :], points - transform[:, 2, :])
        barycentric = np.column_stack((first, 1 - first.sum(axis=1)))
        if np.min(barycentric) < -1e-7:
            raise ValueError('Invalid interpolation weights')
        return self.tri.simplices[simplex], barycentric

    def sample(self, points_rz, values=None):
        ids, weights = self.stencil(points_rz)
        v = self.field.values_pa if values is None else np.asarray(values)
        return np.einsum('ni,nit->nt', weights, v[ids])

    def volume_pressure_integral(self, values):
        """Exact integral of the LINEAR reconstruction times 2*pi*r over triangles."""
        p = self.field.coordinates_rz_m
        vertices = self.tri.simplices
        xyz = p[vertices]
        a, b = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
        area = .5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        r = xyz[:, :, 0]
        coefficients = 2 * np.pi * area[:, None] / 12 * (r.sum(axis=1)[:, None] + r)
        node_weight = np.bincount(vertices.ravel(), weights=coefficients.ravel(), minlength=len(p))
        return node_weight @ values


def read_monitor(path):
    header, data, _ = read_comsol_csv(path)
    if header[0] != 'Time (h)' or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError('Monitor needs strictly increasing Time (h)')
    return header, data


def monitor_coordinates(header, component=None):
    ids, coords = [], []
    for i, label in enumerate(header[1:], 1):
        if component is not None and ('Strain tensor, ' + component + '-component (1)') not in label:
            continue
        if component is None and not label.startswith('Pressure (Pa),'):
            continue
        m = re.search(r'Point: \(([^,]+),\s*([^\)]+)\)', label)
        if m is None:
            raise ValueError('Coordinate missing from header: ' + label)
        ids.append(i)
        coords.append([float(m.group(1)), float(m.group(2))])
    if not ids:
        raise ValueError('Required monitor component missing')
    return ids, np.asarray(coords)


def rectangle_radius_bounds(tile):
    x0, x1, y0, y1 = tile
    low_x = 0.0 if x0 <= 0 <= x1 else min(abs(x0), abs(x1))
    low_y = 0.0 if y0 <= 0 <= y1 else min(abs(y0), abs(y1))
    return math.hypot(low_x, low_y), math.hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1)))


def build_tiles(radius_m, well_radius_m, min_edge_m, growth, core_edge_m, outer_edge_m):
    """Deterministic graded Cartesian tiles, independent of pressure or strain data."""
    settings = (radius_m, well_radius_m, min_edge_m, growth, core_edge_m, outer_edge_m)
    if not all(np.isfinite(v) and v > 0 for v in settings) or well_radius_m >= radius_m:
        raise ValueError('Invalid positive tiling parameters')
    stack, leaves = [(-radius_m, radius_m, -radius_m, radius_m)], []
    while stack:
        tile = stack.pop()
        x0, x1, y0, y1 = tile
        rlo, rhi = rectangle_radius_bounds(tile)
        if rlo >= radius_m or rhi <= well_radius_m:
            continue
        target = max(min_edge_m, growth * rlo)
        if rlo < well_radius_m < rhi:
            target = min(target, core_edge_m)
        if rlo < radius_m < rhi:
            target = min(target, outer_edge_m)
        if x1 - x0 > target:
            xm, ym = .5 * (x0 + x1), .5 * (y0 + y1)
            stack.extend([(x0, xm, y0, ym), (xm, x1, y0, ym),
                          (x0, xm, ym, y1), (xm, x1, ym, y1)])
        else:
            leaves.append(tile)
        if len(stack) + len(leaves) > 150000:
            raise ValueError('Tiling safety cap exceeded')
    return np.asarray(sorted(leaves), dtype=float)


def average_tile_pressures(sampler, field_values, tiles, *, top_z_m, bottom_z_m,
                           well_radius_m, outer_radius_m, xy_order=4, z_order=3,
                           z_layers=1, zero_below_radius_m=None):
    """Cartesian volume means; NO 2*pi*r weight in Cartesian cuboids.

    Z layering approximates pressure variation with depth. Cells crossing the
    circular core/outer boundary use zero pressure only OUTSIDE defined support;
    partial-volume smearing is a documented finite-tile approximation.
    """
    if top_z_m <= bottom_z_m or z_layers < 1 or xy_order < 1 or z_order < 1:
        raise ValueError('Invalid thickness or quadrature')
    gl, gw = np.polynomial.legendre.leggauss(int(xy_order))
    gz, wz = np.polynomial.legendre.leggauss(int(z_order))
    gx, gy, zz = np.meshgrid(gl, gl, gz, indexing='ij')
    wx, wy, wwz = np.meshgrid(gw / 2, gw / 2, wz / 2, indexing='ij')
    weights = (wx * wy * wwz).ravel()
    dz = (top_z_m - bottom_z_m) / int(z_layers)
    all_tiles, all_means, support_fractions = [], [], []
    for x0, x1, y0, y1 in tiles:
        x, y = (x0+x1)/2+(x1-x0)/2*gx.ravel(), (y0+y1)/2+(y1-y0)/2*gy.ravel()
        r = np.hypot(x, y)
        for layer in range(int(z_layers)):
            zlo = bottom_z_m + layer * dz
            zhi = zlo + dz
            z = .5 * (zlo + zhi) + dz / 2 * zz.ravel()
            active = (r >= well_radius_m) & (r <= outer_radius_m)
            if zero_below_radius_m is not None:
                active &= r >= zero_below_radius_m
            p = np.zeros((len(weights), field_values.shape[1]))
            if active.any():
                p[active] = sampler.sample(np.column_stack((r[active], z[active])), field_values)
            all_means.append(weights @ p)
            support_fractions.append(float(weights[active].sum()))
            # Cartesian bounds and positive-downward source center depth.
            all_tiles.append([x0, x1, y0, y1, -0.5 * (zlo + zhi), dz / 2])
    return np.asarray(all_tiles), np.asarray(all_means), np.asarray(support_fractions)


def build_zz_kernel(tiles, radii_m, depths_m, *, E_pa, nu, alpha,
                    meridian_deg=17.0, progress=None):
    """Return unit-Pa finite-cuboid ZZ strain responses in ns/Pa.

    No extra tile volume is applied to G: the legacy kernel integrates a cuboid.
    Captured warnings are serialized and replayed as a summary, never ignored.
    Invalid/overflow warnings, nonfinite values, and tensor asymmetry fail closed.
    """
    from avant_model.model import multi_station_strain as legacy
    if E_pa <= 0 or not -1 < nu < .5 or not 0 <= alpha <= 1:
        raise ValueError('Invalid elastic properties')
    r, d = np.asarray(radii_m), np.asarray(depths_m)
    if r.shape != d.shape or r.ndim != 1 or not np.isfinite(r).all() or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError('Invalid receiver coordinates')
    angle = np.deg2rad(meridian_deg)
    x, y = r * np.cos(angle), r * np.sin(angle)
    ec = legacy.charac_strain(legacy.linear_trans(alpha, nu, 1., E_pa), nu)
    G = np.empty((len(r), len(tiles)))
    warning_records = []
    for j, (x0, x1, y0, y1, depth, half_thickness) in enumerate(tiles):
        if np.any(np.abs(d-depth) <= half_thickness):
            raise ValueError('This pilot only supports receivers above or below the source layer')
        for i in range(len(r)):
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always', RuntimeWarning)
                tensor = np.asarray(legacy.strain(
                    x=np.float64(x[i]-(x0+x1)/2), y=np.float64(y[i]-(y0+y1)/2),
                    z=np.float64(d[i]), a=(x1-x0)/2, b=(y1-y0)/2,
                    c=half_thickness, h=depth, nu=nu, ec=ec))
            for item in captured:
                entry = dict(tile=j, receiver=i, message=str(item.message),
                             category=item.category.__name__, filename=str(item.filename), lineno=int(item.lineno))
                warning_records.append(entry)
                if 'invalid' in str(item.message).lower() or 'overflow' in str(item.message).lower():
                    raise FloatingPointError('Unsafe legacy evaluation: ' + str(entry))
            if tensor.shape != (3,3) or not np.isfinite(tensor).all():
                raise FloatingPointError('Nonfinite legacy tensor at tile %d receiver %d' % (j, i))
            if not np.allclose(tensor, tensor.T, rtol=1e-12, atol=1e-25):
                raise FloatingPointError('Asymmetric strain tensor')
            G[i, j] = tensor[2,2] * 1e9
        if progress is not None and (j % 250 == 0 or j == len(tiles)-1):
            progress(j+1, len(tiles))
    if warning_records:
        warnings.warn('%d legacy kernel warnings captured; inspect kernel_warnings.json' % len(warning_records), RuntimeWarning)
    return G, warning_records


def kernel_alignment_probe(E_pa=8e9, nu=.25, alpha=.9):
    """Finite and two-sided-continuity diagnostic, not a kernel replacement."""
    from avant_model.model import multi_station_strain as legacy
    ec = legacy.charac_strain(legacy.linear_trans(alpha,nu,1.,E_pa),nu)
    rows, tensors = [], []
    for shift in [-1e-4,-1e-6,0.,1e-6,1e-4]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', RuntimeWarning)
            tensor = legacy.strain(np.float64(100.+shift), np.float64(37.), np.float64(30.),
                                   100., 80., 2.5, ec, 527.5, nu)
        rows.append(dict(shift_m=shift, finite=bool(np.isfinite(tensor).all()),
                         warning_count=len(caught), messages=sorted(set(str(w.message) for w in caught))))
        tensors.append(tensor)
    center = tensors[2]
    scale = max(float(np.max(np.abs(center))),1e-30)
    return dict(cases=rows, max_relative_change_small_shift=float(max(
        np.max(np.abs(tensors[1]-center)), np.max(np.abs(tensors[3]-center)))/scale))


def _version_state(root):
    result = {'python':sys.version, 'platform':platform.platform(), 'numpy':np.__version__}
    import scipy
    result['scipy'] = scipy.__version__
    for name, args in [('git_commit',['rev-parse','HEAD']),('git_status',['status','--short'])]:
        try:
            p = subprocess.run(['git']+args, cwd=str(root), capture_output=True, text=True, check=True)
            result[name] = p.stdout.strip()
        except (OSError,subprocess.CalledProcessError):
            result[name] = None
    return result


def run_case(config_path, output_path, repo_root, *, min_edge=None, growth=None,
             xy_order=None, z_layers=None, meridian_deg=None):
    root, cfgpath, out = Path(repo_root), Path(config_path), Path(output_path)
    if out.exists():
        raise FileExistsError('Use a NEW output directory; no overwrite: ' + str(out))
    cfg = json.loads(cfgpath.read_text(encoding='utf-8'))
    from avant_model.model import multi_station_strain as legacy
    kernel_path = Path(legacy.__file__)
    blob = git_blob(kernel_path)
    if blob != cfg['expected_kernel_git_blob']:
        raise RuntimeError('Legacy kernel differs from inspected source. Review before changing expected hash: '+blob)
    geo, mechanics, mapping = cfg['geometry'], cfg['mechanics'], dict(cfg['mapping'])
    if min_edge is not None: mapping['min_edge_m'] = min_edge
    if growth is not None: mapping['growth'] = growth
    if xy_order is not None: mapping['xy_order'] = xy_order
    if z_layers is not None: mapping['z_layers'] = z_layers
    if meridian_deg is not None: mapping['meridian_deg'] = meridian_deg
    for key in ['xy_order','z_order','z_layers']:
        if type(mapping[key]) is not int or mapping[key] < 1:
            raise ValueError(key+' must be a positive integer')
    out.mkdir(parents=True)
    (out/'figures').mkdir()
    manifest = dict(status='running', scope='fixed-parameter ZZ pilot; NOT inversion or convergence certification',
                    configuration=cfg, mapping_used=mapping, environment=_version_state(root),
                    kernel_file=str(kernel_path), kernel_normalized_git_blob=blob,
                    module_sha256=sha256(__file__), inputs={})
    write_json(out/'manifest.json',manifest)
    started = time.perf_counter()
    try:
        fields, mons, observed, columns, states = {}, {}, {}, {}, []
        case_dir = root / cfg['case_dir']
        for phase in ['injection','recovery']:
            fpath=case_dir/'raw'/'pressure_fields'/('horizon_pressure_field_'+phase+'.csv')
            fields[phase]=PressureField.read(fpath,cfg['field_time_unit'])
            ppath=case_dir/'raw'/'monitors'/('pressure_'+phase+'.csv')
            spath=case_dir/'raw'/'monitors'/('shallow_strain_'+phase+'.csv')
            ph,pd=read_monitor(ppath); sh,sd=read_monitor(spath)
            pi,pcoords=monitor_coordinates(ph); si,scoords=monitor_coordinates(sh,'ZZ')
            if not np.array_equal(fields[phase].times_h,pd[:,0]) or not np.array_equal(pd[:,0],sd[:,0]):
                raise ValueError('Saved times are not exactly matched across field and monitors')
            if len(si)!=len(cfg['receivers']['radii_m']) or not np.allclose(scoords[:,0],cfg['receivers']['radii_m'],atol=.006,rtol=0) or not np.allclose(scoords[:,1],-np.asarray(cfg['receivers']['depths_m']),atol=1e-9,rtol=0):
                raise ValueError('Receiver order/coordinates differ; do not silently reorder')
            mins,maxs=fields[phase].coordinates_rz_m.min(axis=0),fields[phase].coordinates_rz_m.max(axis=0)
            if not np.allclose([mins[0],maxs[0],mins[1],maxs[1]],
                               [geo['well_radius_m'],geo['outer_radius_m'],geo['bottom_z_m'],geo['top_z_m']],atol=1e-7,rtol=0):
                raise ValueError('Field geometry does not match configured loading support')
            mons[phase]=(pd[:,0],pd[:,pi],pcoords)
            observed[phase]=sd[:,si]*1e9
            columns[phase]=sh
            for path in [fpath,ppath,spath]: manifest['inputs'][str(path.relative_to(root))]=sha256(path)
        if not np.array_equal(fields['injection'].coordinates_rz_m,fields['recovery'].coordinates_rz_m):
            raise ValueError('Field coordinate order differs across phases')
        if columns['injection']!=columns['recovery']:
            raise ValueError('Strain header mismatch')
        sample_columns, obs = [], []
        for spec in cfg['states']:
            phase, t=spec['phase'],spec['time_h']
            j=time_index(fields[phase].times_h,t)
            sample_columns.append(fields[phase].values_pa[:,j]);obs.append(observed[phase][j])
            states.append(dict(phase=phase,time_h=float(t)))
        values=np.column_stack(sample_columns);obs=np.asarray(obs)
        sampler=LinearFieldSampler(fields['injection'])
        audit_rows=[]
        for phase in ['injection','recovery']:
            times,pm,pcoords=mons[phase]
            reconstruction=sampler.sample(pcoords,fields[phase].values_pa).T
            hyd=cfg['hydraulics']['surface_pressure_pa']-cfg['hydraulics']['rho_kg_m3']*cfg['hydraulics']['g_m_s2']*pcoords[:,1]
            residual=reconstruction-(pm-hyd[None,:])
            audit_rows.append(dict(phase=phase,n_values=int(residual.size),
                                   reconstruction_rmse_pa=float(np.sqrt(np.mean(residual**2))),
                                   max_abs_reconstruction_error_pa=float(np.max(np.abs(residual)))))
        write_rows(out/'field_monitor_reconstruction.csv',audit_rows)
        time19i=time_index(fields['injection'].times_h,19.)
        time19r=time_index(fields['recovery'].times_h,19.)
        field_jump=fields['recovery'].values_pa[:,time19r]-fields['injection'].values_pa[:,time19i]
        r=fields['injection'].coordinates_rz_m[:,0]
        manifest['initialization_audit']=dict(
            max_initial_field_pa=float(np.max(np.abs(fields['injection'].values_pa[:,0]))),
            max_handoff_field_pa=float(np.max(np.abs(field_jump))),
            max_handoff_beyond_10m_pa=float(np.max(np.abs(field_jump[r>=10]))),
            near_well_issue_retained=True)
        print('Building geometry-controlled tiles and pressure averages...',flush=True)
        xy=build_tiles(geo['outer_radius_m'],geo['well_radius_m'],mapping['min_edge_m'],
                       mapping['growth'],mapping['core_edge_m'],mapping['outer_edge_m'])
        tile_args=dict(top_z_m=geo['top_z_m'],bottom_z_m=geo['bottom_z_m'],
                       well_radius_m=geo['well_radius_m'],outer_radius_m=geo['outer_radius_m'],
                       xy_order=mapping['xy_order'],z_order=mapping['z_order'],z_layers=mapping['z_layers'])
        tiles,means,fractions=average_tile_pressures(sampler,values,xy,**tile_args)
        _,cut_means,_=average_tile_pressures(sampler,values,xy,zero_below_radius_m=cfg['diagnostic_core_cutoff_m'],**tile_args)
        volumes=(tiles[:,1]-tiles[:,0])*(tiles[:,3]-tiles[:,2])*(2*tiles[:,5])
        expected_volume=np.pi*(geo['outer_radius_m']**2-geo['well_radius_m']**2)*(geo['top_z_m']-geo['bottom_z_m'])
        manifest['support_volume_relative_quadrature_error']=float((volumes@fractions)/expected_volume-1)
        integral_reference=sampler.volume_pressure_integral(values)
        integral_tiles=volumes@means
        mapping_rows=[]
        for j,state in enumerate(states):
            mapping_rows.append(dict(**state,field_integral_pa_m3=float(integral_reference[j]),
                                     tiles_integral_pa_m3=float(integral_tiles[j]),
                                     relative_difference=float((integral_tiles[j]-integral_reference[j])/max(abs(integral_reference[j]),1.))))
        write_rows(out/'pressure_mapping_integrals.csv',mapping_rows)
        write_rows(out/'tiles.csv',[dict(tile=j,x0_m=t[0],x1_m=t[1],y0_m=t[2],y1_m=t[3],
                                         depth_m=t[4],half_thickness_m=t[5],active_fraction=fractions[j]) for j,t in enumerate(tiles)])
        print('Evaluating original finite-cuboid kernel: %d tiles x %d receivers' % (len(tiles),len(cfg['receivers']['radii_m'])),flush=True)
        G,kernel_warnings=build_zz_kernel(tiles,cfg['receivers']['radii_m'],cfg['receivers']['depths_m'],
                                          E_pa=mechanics['E_pa'],nu=mechanics['nu'],alpha=mechanics['alpha'],
                                          meridian_deg=mapping['meridian_deg'],
                                          progress=lambda n,total: print('  kernel tiles %d/%d' % (n,total),flush=True))
        pred=means.T@G.T; cut_pred=cut_means.T@G.T
        if not np.isfinite(pred).all(): raise FloatingPointError('Nonfinite predictions')
        rows=[]
        for it,state in enumerate(states):
            for k,radius in enumerate(cfg['receivers']['radii_m']):
                rows.append(dict(**state,receiver=cfg['receivers']['labels'][k],radius_m=radius,
                                 component='ZZ',observed_ns=float(obs[it,k]),predicted_ns=float(pred[it,k]),
                                 residual_ns=float(pred[it,k]-obs[it,k]),
                                 contribution_r_below_cutoff_ns=float(pred[it,k]-cut_pred[it,k])))
        write_rows(out/'zz_comparison.csv',rows)
        write_json(out/'kernel_warnings.json',kernel_warnings)
        write_json(out/'kernel_alignment_probe.json',kernel_alignment_probe(**mechanics))
        np.savez_compressed(out/'mapping_and_kernel.npz',tiles=tiles,pressure_means_pa=means,
                            kernel_zz_ns_per_pa=G,observed_zz_ns=obs,predicted_zz_ns=pred)
        # Initial state and each phase are reported; no scalar fit is computed.
        residual=pred-obs
        manifest.update(status='completed_diagnostic',n_tiles=len(tiles),n_receivers=len(pred[0]),
                        n_states=len(states),kernel_warning_count=len(kernel_warnings),
                        all_selected_states_rmse_ns=float(np.sqrt(np.mean(residual**2))),
                        max_abs_residual_ns=float(np.max(np.abs(residual))),
                        max_core_cutoff_contribution_ns=float(np.max(np.abs(pred-cut_pred))),
                        elapsed_s=time.perf_counter()-started,
                        limitations=['ZZ-only fixed-parameter pilot; no inversion performed',
                                     'Cartesian piecewise-constant cuboid loading; geometry/mapping refinement required',
                                     'Original COMSOL FE connectivity not exported; linear reconstruction used',
                                     'COMSOL finite boundaries differ from analytical half-space',
                                     'No smoothing, pressure clipping, fitted amplitude, or phase averaging',
                                     'Near-well initialization issue retained and tested by a labelled cutoff diagnostic'])
        # Figure creation is optional to the scientific calculation but available by default.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for k,name in enumerate(cfg['receivers']['labels']):
            fig,ax=plt.subplots(figsize=(8,4.8))
            for phase,style in [('injection','-'),('recovery','--')]:
                ids=[i for i,s in enumerate(states) if s['phase']==phase]
                order=sorted(ids,key=lambda i:states[i]['time_h'])
                tx=[states[i]['time_h'] for i in order]
                ax.plot(tx,obs[order,k],marker='o',linestyle=style,label='COMSOL '+phase)
                ax.plot(tx,pred[order,k],marker='x',linestyle=style,label='Analytical '+phase)
            ax.set(xlabel='Time (h)',ylabel='Vertical strain (nanostrain)',title=name+' - fixed-parameter ZZ pilot')
            ax.grid(True,alpha=.25); ax.legend(fontsize=8);fig.tight_layout()
            for suffix in ['png','svg']:fig.savefig(out/'figures'/('zz_'+name+'.'+suffix),dpi=400)
            plt.close(fig)
        write_json(out/'manifest.json',manifest)
        text = ['# Axisymmetric mechanical verification: ZZ diagnostic','',
                '**Status: computed; not a convergence or inversion acceptance certificate.**','',
                'No parameters were fitted. The original cuboid strain routine was called unchanged.',
                'Full annular support is represented; only the physical core/outside radius has zero loading.',
                '', 'Tiles: %d; receivers: %d; selected phase/time states: %d.' % (len(tiles),len(pred[0]),len(states)),
                'RMSE across selected states: %.9g ns; maximum absolute residual: %.9g ns.' % (manifest['all_selected_states_rmse_ns'],manifest['max_abs_residual_ns']),
                'These values may indicate a genuine mismatch. Do not tune alpha/E to hide it.',
                '', 'See zz_comparison.csv, pressure_mapping_integrals.csv, kernel_warnings.json and manifest.json.',
                'Next: compare tile refinement, quadrature, vertical splitting, meridian rotation, and COMSOL boundary/mesh sensitivity.',
                'The r<cutoff removal is a diagnostic only and is never substituted for the baseline prediction.']
        (out/'SUMMARY.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
        return manifest
    except Exception as exc:
        manifest.update(status='failed',error=repr(exc),elapsed_s=time.perf_counter()-started)
        write_json(out/'manifest.json',manifest)
        raise
