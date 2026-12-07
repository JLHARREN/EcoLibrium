import numpy as np
import pandas as pd
import pytest

import inout.readconfig as rc        # import first: resolves the force module imports
import inout.messages as msg
import force_modules.thrusters as thrusters
import force_modules.current_forces_from_file as current
import force_modules.dynamic_allowance as dynamics
import core.envelope as envelope


@pytest.fixture(autouse=True)
def fresh_ids():
    rc.unique_ids.clear()
    msg.init_errors()


def azimuth(zones, name='Az'):
    cd = {'location_m': ['0 0 0', {}], 'max_thrust_kN': ['100', {}], 'max_power_kW': ['1000', {}],
          'thrust_ratio': ['1', {}], 'azimuth': ['0', {}]}
    for i, z in enumerate(zones):
        cd[f'forbiddenZone{i}'] = [None, z]
    return thrusters.AzimuthThruster(name, '', cd, {}, {})


def test_azimuth_sectors_skip_forbidden_zones():
    t = azimuth([{'centre_deg': '90', 'halfwidth_deg': '30', 'dependsOn': 'Other'}])
    fm = {'Az': t, 'Other': None}
    assert t.allowed_sectors(fm) == [(0.0, 60.0), (120.0, 360.0)]
    # the azimuth parameter runs over the 300 deg of allowed directions only
    for s, expected in [(0.0, 0.0), (0.1, 30.0), (0.2, 120.0), (0.5, 210.0)]:
        t.s = s
        assert t.angle(fm) == pytest.approx(expected)


def test_zone_is_ignored_when_its_thruster_is_absent():
    t = azimuth([{'centre_deg': '90', 'halfwidth_deg': '30', 'dependsOn': 'Other'}])
    assert t.allowed_sectors({'Az': t}) == [(0.0, 360.0)]


def test_zone_across_zero_degrees():
    t = azimuth([{'centre_deg': '0', 'halfwidth_deg': '10'}])
    assert t.allowed_sectors({'Az': t}) == [(10.0, 350.0)]


def test_tunnel_thrust_power_and_reverse():
    cd = {'location_m': ['100 0 0', {}], 'max_thrust_kN': ['200', {}], 'max_reverse_kN': ['150', {}],
          'max_power_kW': ['2000', {}], 'efficiency': ['0.8', {}], 'thrust_ratio': ['0.25', {}]}
    t = thrusters.TunnelThruster('Tun', '', cd, {}, {})
    F, M = t.calc({}, {}, {}, {})
    assert F[1] == pytest.approx(-0.25*200e3*0.8)        # default direction: to starboard
    assert M[2] == pytest.approx(100*F[1])
    assert t.results['PD'] == pytest.approx(2000*0.25**1.5)
    t.u = -1.0
    F, M = t.calc({}, {}, {}, {})
    assert F[1] == pytest.approx(150e3*0.8)


def test_current_loads_mirror_to_port(tmp_path):
    f = tmp_path / 'cur.csv'
    pd.DataFrame({'beta': [0, 90, 180], 'Xp': [-0.01, 0.0, 0.01], 'Yp': [0.0, 0.5, 0.0],
                  'Np': [0.0, 0.02, 0.0]}).to_csv(f, sep=';', index=False)
    m = current.CurrentForcesFromFile('Cur', str(tmp_path), {'filename': ['cur.csv', {'degree': '1'}]}, {}, {})
    ship = {'Lpp_m': 100.0, 'T_m': 5.0}
    env = {'rho_sea_kgm3': 1000.0, 'current_speed_ms': 2.0, 'current_dir_deg': 90.0}
    q = 0.5*1000*4
    F, M = m.calc({}, ship, env, {})
    assert F[1] == pytest.approx(q*100*5*0.5)
    assert M[2] == pytest.approx(q*100**2*5*0.02 + 50*F[1])   # about Lpp/2 -> about origin
    env['current_dir_deg'] = 270.0
    F2, M2 = m.calc({}, ship, env, {})
    assert F2[1] == pytest.approx(-F[1]) and M2[2] == pytest.approx(-M[2])


class Fixed:
    def __init__(self, F, M):
        self.F, self.M = F, M


def test_dynamic_allowance_scales_about_half_lpp(tmp_path):
    (tmp_path / 'dyn.dat').write_text('0 0.1 0.2 0.3\n180 0.1 0.2 0.3\n')
    cd = {'modules': ['A, B', {}], 'filename': ['dyn.dat', {}]}
    d = dynamics.DynamicAllowanceFromFile('Dyn', str(tmp_path), cd, {}, {})
    ship = {'Lpp_m': 100.0}
    a = Fixed([10.0, 20.0, 0.0], [0.0, 0.0, 50*20.0 + 300.0])   # N about Lpp/2 = 300
    fm = {'A': a, 'B': Fixed([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]), 'Dyn': d}
    F, M = d.calc({}, ship, {'TWD_deg': 90.0}, fm)
    assert F[0] == pytest.approx(1.0) and F[1] == pytest.approx(4.0)
    assert M[2] == pytest.approx(0.3*300 + 50*4.0)


def test_sea_state_table_interpolates_and_goes_to_zero(tmp_path):
    (tmp_path / 'ss.dat').write_text('# wind Hs Tp\n10 2 6\n20 4 8\n')
    t = envelope.read_sea_state_table(str(tmp_path / 'ss.dat'))
    assert envelope.sea_state(t, 15) == pytest.approx((3.0, 7.0))
    assert envelope.sea_state(t, 5) == pytest.approx((1.0, 6.0))
    assert envelope.sea_state(t, 40) == pytest.approx((4.0, 8.0))
