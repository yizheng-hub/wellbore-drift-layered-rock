"""Coordinate-explicit reconstruction of Gao/Liu's formation-force model.

Source: 正交各向异性地层对井斜的影响_高德利.pdf, PDF pp.2--5,
Eqs. (2),(3),(6)--(13). This returns dimensionless formation-force parameters,
NOT displacement, curvature, or a calibrated anisotropy measurement.

Coordinates: east, north, down; azimuth north-clockwise; dip azimuth down-dip.
Bit basis: increasing inclination, DECREASING azimuth, forward tangent.
The latter sign follows the original paper, not the regional DF1/DF2 sheet.
Orthotropic drillability ratios: dip-plane/normal = 1-h1;
strike/normal = 1-h2. Negative h is admissible; h>=1 is singular/nonpositive.
"""
from pathlib import Path
import hashlib
import json
import math

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/knowledge_discovery/classical_model_adaptation_precheck_20261023'


def frames(inclination_deg,azimuth_deg,dip_deg,down_dip_azimuth_deg):
    if not 0<=inclination_deg<=180 or not 0<=dip_deg<90:
        raise ValueError('Invalid inclination or bedding dip')
    i,a,d,p=np.deg2rad([inclination_deg,azimuth_deg,dip_deg,down_dip_azimuth_deg])
    tangent=np.array([np.sin(i)*np.sin(a),np.sin(i)*np.cos(a),np.cos(i)])
    inc=np.array([np.cos(i)*np.sin(a),np.cos(i)*np.cos(a),-np.sin(i)])
    dec_az=np.array([-np.cos(a),np.sin(a),0.])
    # Bedding plane D = E*tan(d)*sin(p) + N*tan(d)*cos(p) + constant.
    normal=np.array([-np.sin(d)*np.sin(p),-np.sin(d)*np.cos(p),np.cos(d)])
    strike=np.array([np.cos(p),-np.sin(p),0.])
    return np.column_stack([inc,dec_az,tangent]),normal,strike


def formation_parameters(inclination_deg,azimuth_deg,dip_deg,down_dip_azimuth_deg,h1,h2):
    if not np.isfinite([inclination_deg,azimuth_deg,dip_deg,down_dip_azimuth_deg,h1,h2]).all():
        raise ValueError('Nonfinite input')
    if h1>=1 or h2>=1:
        raise ValueError('Strictly positive drillabilities require h1<1 and h2<1')
    basis,n,s=frames(inclination_deg,azimuth_deg,dip_deg,down_dip_azimuth_deg)
    tensor=(1-h1)*np.eye(3)+h1*np.outer(n,n)+(h1-h2)*np.outer(s,s)
    t=basis.T@tensor@basis
    matrix=t[:2,:2];drive=t[:2,2]
    # Direct numerical form of the two rational expressions in Eq.(12).
    g=np.linalg.solve(matrix,drive)
    return {'G_inclination':float(g[0]),'G_decreasing_azimuth':float(g[1]),
            'force_parameter_world_vector':basis[:,:2]@g,'bit_tensor':t,
            'bit_basis':basis,'formation_tensor':tensor,
            'determinant':float(np.linalg.det(matrix))}


def main():
    rng=np.random.default_rng(20261023);cases=[];max_equation_error=0.;max_rotation_error=0.;max_vertical_frame_error=0.
    def check(name,ok):
        if not ok:raise AssertionError(name)
        cases.append({'case':name,'passed':True})
    for _ in range(300):
        inc,az,dip,phi=rng.uniform(.1,30),rng.uniform(0,360),rng.uniform(0,30),rng.uniform(0,360)
        h1,h2=rng.uniform(-1,.8,size=2)
        r=formation_parameters(inc,az,dip,phi,h1,h2);t=r['bit_tensor'];g=np.array([r['G_inclination'],r['G_decreasing_azimuth']])
        # With W=1 and the balancing mechanical lateral force -G, the lateral
        # velocity in the original three-dimensional drilling equation is zero.
        v=t@np.r_[-g,1.]
        max_equation_error=max(max_equation_error,float(np.max(np.abs(v[:2]))))
        den=t[0,0]*t[1,1]-t[0,1]*t[1,0]
        direct=np.array([(t[1,1]*t[0,2]-t[1,0]*t[1,2])/den,(t[0,0]*t[1,2]-t[0,1]*t[0,2])/den])
        check('eq12_matches_matrix_solution' if not cases else 'eq12_case_'+str(len(cases)),np.allclose(direct,g,atol=1e-12,rtol=1e-12))
        turn=73.
        q=formation_parameters(inc,az+turn,dip,phi+turn,h1,h2)
        max_rotation_error=max(max_rotation_error,abs(q['G_inclination']-g[0]),abs(q['G_decreasing_azimuth']-g[1]))
    check('steady_velocity_equation',max_equation_error<1e-12)
    check('horizontal_rotation_invariance',max_rotation_error<1e-12)
    r=formation_parameters(2,40,6,120,0,0)
    check('isotropy_zero_formation_force',abs(r['G_inclination'])+abs(r['G_decreasing_azimuth'])<1e-12)
    r=formation_parameters(0,0,0,0,.4,.2)
    check('vertical_well_horizontal_bedding_zero_force',abs(r['G_inclination'])+abs(r['G_decreasing_azimuth'])<1e-12)
    a=formation_parameters(0,0,10,45,.4,.4)['force_parameter_world_vector']
    for az in [10,60,90,180,270]:
        b=formation_parameters(0,az,10,45,.4,.4)['force_parameter_world_vector']
        max_vertical_frame_error=max(max_vertical_frame_error,float(np.max(np.abs(a-b))))
    check('vertical_well_arbitrary_azimuth_frame_invariance',max_vertical_frame_error<1e-12)
    for az in [45,225]:
        r=formation_parameters(2,az,10,45,.4,.4)
        check('transverse_isotropy_dip_plane_zero_azimuth_force_'+str(az),abs(r['G_decreasing_azimuth'])<1e-12)
    try:
        formation_parameters(0,0,10,45,1,.4)
        raise AssertionError('Invalid anisotropy accepted')
    except ValueError:
        check('nonpositive_drillability_rejected',True)
    OUT.mkdir(parents=True,exist_ok=True)
    result={'status':'passed','equation_12_random_cases':300,'max_lateral_velocity_error':max_equation_error,
        'max_coordinate_rotation_error':max_rotation_error,'max_vertical_frame_error':max_vertical_frame_error,
        'tests':cases[-8:],'meaning':'original dimensionless formation force; not displacement or curvature; no field calibration',
        'source_pdf':'references/literature/正交各向异性地层对井斜的影响_高德利.pdf',
        'source_pdf_sha256':hashlib.sha256((ROOT/'references/literature/正交各向异性地层对井斜的影响_高德利.pdf').read_bytes()).hexdigest(),
        'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/'高德利原式复现核查.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='tests'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
