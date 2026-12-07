import numpy as np
import pytest

import inout.readconfig as rc        # import first: resolves the force module imports
import inout.messages as msg
import force_modules.current_drag_element as cde
import core.envelope as envelope


@pytest.fixture(autouse=True)
def fresh_ids():
    rc.unique_ids.clear()
    msg.init_errors()


def test_turbine_drag_from_ahead_pulls_aft_and_yaws():
    cd = {'area_m2': ['100', {}], 'drag_coefficient': ['2.0', {}], 'location_m': ['70 45 -5', {}]}
    m = cde.CurrentDragElement('Turbine', '', cd, {}, {})
    env = {'rho_sea_kgm3': 1025.0, 'current_speed_ms': 1.0, 'current_dir_deg': 0.0}
    F, M = m.calc({}, {}, env, {})
    assert F[0] == pytest.approx(-0.5*1025*2*100) and F[1] == pytest.approx(0.0, abs=1e-6)
    assert M[2] == pytest.approx(-45 * F[0])          # port side drag aft: bow turns to port (+Mz)
    env['current_dir_deg'] = 90.0                     # from starboard: pushed to port
    F, M = m.calc({}, {}, env, {})
    assert F[1] == pytest.approx(0.5*1025*2*100) and F[0] == pytest.approx(0.0, abs=1e-6)


def test_envelope_fixed_wave_and_current_directions():
    E = {'wave_offset_deg': 0.0, 'sea_state': None, 'wave_direction_deg': 270.0, 'current_direction_deg': 0.0}
    env = {'current_dir_deg': 0.0, 'mainwavedir_deg': 0.0}
    envelope.set_environment(env, E, 120.0, 20.0)
    assert env['TWD_deg'] == 120.0 and env['mainwavedir_deg'] == 270.0 and env['current_dir_deg'] == 0.0
    E.update(wave_direction_deg=None, current_direction_deg=None)
    envelope.set_environment(env, E, 120.0, 20.0)
    assert env['mainwavedir_deg'] == 120.0 and env['current_dir_deg'] == 120.0


def test_plot_subtitle_describes_fixed_directions():
    E = {'wave_offset_deg': 0.0, 'wave_direction_deg': None, 'current_direction_deg': None}
    assert envelope.describe_directions(E) == 'wind, waves and current from the same direction'
    E.update(wave_direction_deg=270.0, current_direction_deg=0.0)
    s = envelope.describe_directions(E)
    assert 'waves fixed from 270 deg' in s and 'current fixed from 0 deg' in s
