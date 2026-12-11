"""Tests for the add-only COMSOL mechanical adapter (not COMSOL validation)."""
from pathlib import Path
import warnings
import numpy as np
import pytest

from avant_model.verification.axisymmetric_mechanics import (
    PressureField, LinearFieldSampler, read_comsol_csv, time_index,
    monitor_coordinates, rectangle_radius_bounds, build_tiles,
    average_tile_pressures, build_zz_kernel, kernel_alignment_probe,
    git_blob, EXPECTED_KERNEL_BLOB, run_case)
from avant_model.model import multi_station_strain as legacy


def write_field(tmp_path, header=None, rows=None):
    path=tmp_path/'field.csv'
    header=header or '% R,Z,vf_dp (Pa) @ t=0,vf_dp (Pa) @ t=19'
    rows=rows or ['1,-2,0,2','3,-2,0,2','1,-1,0,2','3,-1,0,2']
    path.write_text('% Length unit,m\n'+header+'\n'+'\n'.join(rows)+'\n',encoding='utf-8')
    return path


def fake_field(value=2.):
    coords=np.array([[.75,-2],[100,-2],[.75,-1],[100,-1]],dtype=float)
    return PressureField(coords,np.array([0.]),np.full((4,1),value),'synthetic','declared')


def test_native_field_reader(tmp_path):
    f=PressureField.read(write_field(tmp_path),'h')
    assert f.values_pa.shape==(4,2)
    assert f.times_h.tolist()==[0.,19.]
    assert np.all(f.values_pa[:,1]==2)


@pytest.mark.parametrize('unit',['s','day','',None])
def test_requires_declared_hours(tmp_path,unit):
    with pytest.raises(ValueError): PressureField.read(write_field(tmp_path),unit)


@pytest.mark.parametrize('label',['p (Pa)','vf_dp (kPa)','pressure'])
def test_rejects_absolute_pressure_or_wrong_units(tmp_path,label):
    p=write_field(tmp_path,header='%% R,Z,%s @ t=0,%s @ t=19' % (label,label))
    with pytest.raises(ValueError): PressureField.read(p,'h')


@pytest.mark.parametrize('row',['1,-2,nan,2','1,-2,inf,2','1,-2,0'])
def test_rejects_invalid_values_or_ragged_rows(tmp_path,row):
    with pytest.raises(ValueError):read_comsol_csv(write_field(tmp_path,rows=[row]))


def test_rejects_duplicate_coordinates(tmp_path):
    p=write_field(tmp_path,rows=['1,-2,0,2','1,-2,0,2'])
    with pytest.raises(ValueError,match='Duplicate field'): PressureField.read(p,'h')


def test_rejects_duplicate_columns(tmp_path):
    p=write_field(tmp_path,header='% R,Z,vf_dp (Pa) @ t=0,vf_dp (Pa) @ t=0')
    with pytest.raises(ValueError,match='Duplicate headers'):read_comsol_csv(p)


@pytest.mark.parametrize('times',[[19.,0.],[19.,19.]])
def test_rejects_disordered_or_duplicate_times(tmp_path,times):
    p=write_field(tmp_path,header='%% R,Z,vf_dp (Pa) @ t=%g,vf_dp (Pa) @ t=%g' % tuple(times))
    with pytest.raises(ValueError):PressureField.read(p,'h')


def test_time_matching_is_exact_not_interpolation():
    assert time_index([0,1,19],19)==2
    with pytest.raises(ValueError):time_index([0,1,19],2)
    with pytest.raises(ValueError):time_index([19,19],19)


def test_channel_component_selection():
    h=['Time (h)','Strain tensor, ZZ-component (1), Point: (352.24, -30)',
       'Strain tensor, RZ-component (1), Point: (352.24, -30)']
    ids,c=monitor_coordinates(h,'ZZ')
    assert ids==[1]
    assert c.tolist()==[[352.24,-30]]


def test_linear_reconstruction_is_exact_for_affine_field():
    f=fake_field();r,z=f.coordinates_rz_m.T
    values=(3+2*r-5*z)[:,None]
    s=LinearFieldSampler(f);q=np.array([[1,-1.1],[25,-1.5],[99,-1.9]])
    np.testing.assert_allclose(s.sample(q,values)[:,0],3+2*q[:,0]-5*q[:,1],atol=1e-12)


def test_reconstruction_rejects_extrapolation():
    with pytest.raises(ValueError,match='No extrapolation'): LinearFieldSampler(fake_field()).sample([[101,-1.5]])


def test_axisymmetric_volume_integral_constant():
    f=fake_field(2.);actual=LinearFieldSampler(f).volume_pressure_integral(f.values_pa)[0]
    assert actual==pytest.approx(2*np.pi*(100**2-.75**2),rel=1e-13)


@pytest.mark.parametrize('tile,expected',[
    ((-1,1,-1,1),(0,np.sqrt(2))),((2,3,4,5),(np.sqrt(20),np.sqrt(34)))])
def test_radius_bounds(tile,expected):
    np.testing.assert_allclose(rectangle_radius_bounds(tile),expected)


def test_tiles_deterministic_and_nonoverlapping():
    t=build_tiles(10,.75,2,.5,.25,2)
    np.testing.assert_array_equal(t,build_tiles(10,.75,2,.5,.25,2))
    for i,a in enumerate(t):
        for b in t[i+1:]:
            area=max(0,min(a[1],b[1])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[2],b[2]))
            assert area==0
        lo,hi=rectangle_radius_bounds(a)
        assert lo<10 and hi>.75


@pytest.mark.parametrize('radius,rw,h,g,c,o',[(0,.75,2,.5,.25,2),(10,11,2,.5,.25,2),(10,.75,-1,.5,.25,2)])
def test_invalid_tiling(radius,rw,h,g,c,o):
    with pytest.raises(ValueError):build_tiles(radius,rw,h,g,c,o)


def test_cartesian_tile_mean_has_no_cylindrical_jacobian():
    f=fake_field(2);s=LinearFieldSampler(f)
    t,p,frac=average_tile_pressures(s,f.values_pa,np.array([[10,12,10,12]]),
            top_z_m=-1,bottom_z_m=-2,well_radius_m=.75,outer_radius_m=100)
    np.testing.assert_allclose(p,2,atol=1e-14)
    np.testing.assert_allclose(frac,1)
    assert t[0,4]==1.5 and t[0,5]==.5


def test_core_mask_excludes_pressure_not_solid():
    f=fake_field(2);s=LinearFieldSampler(f)
    _,p,frac=average_tile_pressures(s,f.values_pa,np.array([[-.1,.1,-.1,.1]]),
            top_z_m=-1,bottom_z_m=-2,well_radius_m=.75,outer_radius_m=100)
    assert p[0,0]==0 and frac[0]==0


def test_depth_splitting_uses_correct_layer_centers():
    f=fake_field(2);s=LinearFieldSampler(f)
    t,p,frac=average_tile_pressures(s,f.values_pa,np.array([[10,12,10,12]]),
            top_z_m=-1,bottom_z_m=-2,well_radius_m=.75,outer_radius_m=100,z_layers=2)
    np.testing.assert_allclose(t[:,4],[1.75,1.25]);np.testing.assert_allclose(t[:,5],.25)
    np.testing.assert_allclose(p,2)


def test_kernel_source_is_original():
    assert git_blob(Path(legacy.__file__))==EXPECTED_KERNEL_BLOB


def sample_kernel(alpha=.9):
    t=np.array([[-50,50,-40,40,527.5,2.5]])
    return build_zz_kernel(t,[320],[30],E_pa=8e9,nu=.25,alpha=alpha)[0]


def test_unit_pressure_is_already_volume_integrated():
    G=sample_kernel();phi=np.deg2rad(17)
    ec=legacy.charac_strain(legacy.linear_trans(.9,.25,1,8e9),.25)
    v=legacy.strain(np.float64(320*np.cos(phi)),np.float64(320*np.sin(phi)),np.float64(30),50,40,2.5,ec,527.5,.25)[2,2]*1e9
    assert G[0,0]==pytest.approx(v,rel=1e-14)
    np.testing.assert_array_equal(G@np.zeros(1),[0.])


def test_alpha_linear_without_changing_pressure():
    np.testing.assert_allclose(sample_kernel(.45),sample_kernel(.9)/2,rtol=1e-13)


def test_exact_partition_superposition_for_uniform_pressure():
    p=np.array([[-80,80,-70,70,527.5,2.5]])
    children=np.array([[-80,0,-70,0,527.5,2.5],[0,80,-70,0,527.5,2.5],
                       [-80,0,0,70,527.5,2.5],[0,80,0,70,527.5,2.5]])
    a=build_zz_kernel(p,[320],[30],E_pa=8e9,nu=.25,alpha=.9)[0]
    b=build_zz_kernel(children,[320],[30],E_pa=8e9,nu=.25,alpha=.9)[0]
    np.testing.assert_allclose(a[:,0],b.sum(axis=1),rtol=5e-10,atol=1e-19)


def test_alignment_is_finite_and_continuous_without_kernel_edit():
    d=kernel_alignment_probe()
    assert all(c['finite'] for c in d['cases'])
    assert d['cases'][2]['warning_count']>0
    assert d['max_relative_change_small_shift']<1e-6


def test_zz_matches_independent_displacement_finite_difference():
    kw=dict(x=np.float64(320.),y=np.float64(77.),z=np.float64(30.),a=70.,b=90.,c=2.5,h=527.5,nu=.25,
            ec=legacy.charac_strain(legacy.linear_trans(.9,.25,1,8e9),.25))
    plus,minus=dict(kw),dict(kw);plus['z']+=.01;minus['z']-=.01
    fd=(legacy.disp(**plus)[2]-legacy.disp(**minus)[2])/.02
    assert fd==pytest.approx(legacy.strain(**kw)[2,2],rel=1e-5)


def test_pressure_and_displacement_scaling_no_nan_fill():
    t=np.array([[-10,10,-10,10,30,2.]])
    with pytest.raises(ValueError,match='receivers above or below'):
        build_zz_kernel(t,[50],[30],E_pa=8e9,nu=.25,alpha=.9)


def test_output_clobber_protection(tmp_path):
    with pytest.raises(FileExistsError):run_case(tmp_path/'absent.json',tmp_path,tmp_path)
