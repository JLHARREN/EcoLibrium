import numpy as np
import pytest

import inout.readconfig as rc        # import first: resolves the force module imports
import inout.messages as msg
import force_modules.thrusters as thrusters
import core.allocation_lp as alp
import utils.waves as waves

CONFIG = {'Weights_F': [1, 1, 0], 'Weights_M': [0, 0, 0.01]}


@pytest.fixture(autouse=True)
def fresh_ids():
    rc.unique_ids.clear()
    msg.init_errors()


def azimuth(name, x, zones=()):
    cd = {'location_m': [f'{x} 0 0', {}], 'max_thrust_kN': ['100', {}], 'max_power_kW': ['1000', {}],
          'thrust_ratio': ['0', {'state_id': name + 'u'}], 'azimuth': ['0', {'state_id': name + 'a'}]}
    for i, z in enumerate(zones):
        cd[f'forbiddenZone{i}'] = [None, z]
    return thrusters.AzimuthThruster(name, '', cd, {}, {})


def tunnel(name, x):
    cd = {'location_m': [f'{x} 0 0', {}], 'max_thrust_kN': ['50', {}], 'max_reverse_kN': ['50', {}],
          'max_power_kW': ['500', {}], 'thrust_ratio': ['0', {'state_id': name + 'u'}]}
    return thrusters.TunnelThruster(name, '', cd, {}, {})


def setup(fm):
    names, bounds = [], []
    for n, m in fm.items():
        for sid, var in m.state_variables.items():
            names.append(sid)
            bounds.append([-1, 1] if isinstance(m, thrusters.TunnelThruster) else [0, 1])
    return alp.LPAllocation(CONFIG, fm, names, bounds, list(fm)), names


def balance(fm, state, F_env, M_env):
    '''force and moment of all thrusters for the given state plus the environment'''
    F, M = np.array(F_env, float), np.array(M_env, float)
    for m in fm.values():
        for sid, var in m.state_variables.items():
            setattr(m, var, state[sid])
        Fi, Mi = m.calc({}, {}, {}, fm)
        F += Fi
        M += Mi
    return F, M


def test_convex_pieces():
    assert alp.convex_pieces([(0.0, 360.0)]) == [None]
    # allowed 120 -> 60 deg through 0 (300 deg) is joined and split into two 150 deg pieces
    assert alp.convex_pieces([(0.0, 60.0), (120.0, 360.0)]) == [(120.0, 270.0), (270.0, 420.0)]
    assert alp.convex_pieces([(10.0, 100.0)]) == [(10.0, 100.0)]


def test_azimuth_state_inverts_angle_also_at_sector_ends():
    t = azimuth('Az', 0, [{'centre_deg': '90', 'halfwidth_deg': '30'},
                          {'centre_deg': '250', 'halfwidth_deg': '20'}])
    fm = {'Az': t}
    t.angle(fm)
    for a in [0.0, 10.0, 59.999, 60.0, 120.0, 229.0, 230.0, 270.0, 300.0, 359.99]:
        t.s = alp.LPAllocation._azimuth_state(t, a)
        assert 0.0 <= t.s < 1.0
        assert t.angle(fm) == pytest.approx(a, abs=1e-6)


def test_lp_balances_load_through_the_force_modules():
    # azimuth aft may not push to port (60..120 deg forbidden), tunnel forward
    fm = {'Az': azimuth('Az', 0, [{'centre_deg': '90', 'halfwidth_deg': '30'}]), 'Tun': tunnel('Tun', 100)}
    lp, names = setup(fm)
    assert lp.usable()
    # no yaw moment: the tunnel cannot help, the azimuth must push at 135 deg (allowed)
    F_env, M_env = [30e3, -30e3, 0.0], [0.0, 0.0, 0.0]
    state = lp.solve({}, np.array(F_env), np.array(M_env), 100.0)
    assert state is not None
    F, M = balance(fm, state, F_env, M_env)
    assert np.hypot(F[0], F[1]) < 100 and abs(M[2]) < 1e4
    assert fm['Az'].results['angle'] == pytest.approx(135.0, abs=0.5)
    # at 117 deg (inside the forbidden zone) there is no solution
    assert lp.solve({}, np.array([20e3, -40e3, 0.0]), np.zeros(3), 100.0) is None


def test_lp_reports_infeasible_load():
    fm = {'Az': azimuth('Az', 0), 'Tun': tunnel('Tun', 100)}
    lp, names = setup(fm)
    assert lp.solve({}, np.array([150e3, 0, 0]), np.zeros(3), 100.0) is None   # more than 100 kN surge


def test_lp_not_usable_with_fixed_thrust_ratio():
    fm = {'Az': azimuth('Az', 0)}
    lp = alp.LPAllocation(CONFIG, fm, ['Aza'], [[0, 1]], ['Az'])
    assert not lp.usable()


def test_jonswap_without_waves_is_zero():
    f = np.linspace(0.05, 0.5, 20)
    assert np.all(waves.jonswap(f, 0.0, 8.0) == 0.0)


def test_azimuth_reverse_thrust_acts_along_reverse_direction():
    t = azimuth('Prop', 0, [{'centre_deg': '180', 'halfwidth_deg': '135'}])
    t.T_rev = 60e3
    t.u = -0.5
    F, M = t.calc({}, {}, {}, {'Prop': t})
    assert F[0] == pytest.approx(-30e3) and F[1] == pytest.approx(0.0, abs=1e-6)


def test_lp_uses_reverse_thrust_piece():
    # propeller with rudder (force within +-45 deg ahead) at the stern: a pure aft load
    # can only be held by reversed thrust
    prop = azimuth('Prop', 0, [{'centre_deg': '180', 'halfwidth_deg': '135'}])
    prop.T_rev = 60e3
    fm = {'Prop': prop}
    lp = alp.LPAllocation(CONFIG, fm, ['Propu', 'Propa'], [[-1, 1], [0, 1]], ['Prop'])
    assert lp.usable() and 'rev' in lp.thr[0]['pieces']
    state = lp.solve({}, np.array([40e3, 0, 0]), np.zeros(3), 100.0)   # pushes forward: hold aft
    assert state is not None and state['Propu'] == pytest.approx(-40e3/60e3, abs=0.01)
    F, M = balance(fm, state, [40e3, 0, 0], [0, 0, 0])
    assert abs(F[0]) < 100 and abs(F[1]) < 100
    assert lp.solve({}, np.array([70e3, 0, 0]), np.zeros(3), 100.0) is None   # beyond reverse thrust
    # a side load needs the rudder sector: at most 100 kN * sin(45 deg) sideways
    assert lp.solve({}, np.array([-70e3, 70e3, 0]), np.zeros(3), 100.0) is not None
    assert lp.solve({}, np.array([0, 30e3, 0]), np.zeros(3), 100.0) is None   # pure side force impossible
