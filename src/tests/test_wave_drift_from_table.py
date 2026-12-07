import numpy as np
import pytest

import inout.readconfig as rc        # import first: resolves the force module imports
import inout.messages as msg
import force_modules.wave_drift_from_table as wd


@pytest.fixture(autouse=True)
def fresh_ids():
    rc.unique_ids.clear()
    msg.init_errors()


def module(tmp_path):
    (tmp_path / 'w.dat').write_text('# test\ndir_deg Tp_s X Y N\n'
                                    '0 6 -100 0 0\n0 10 -50 0 0\n'
                                    '90 8 0 1000 2000\n'
                                    '270 8 0 -1000 -2000\n')
    return wd.WaveDriftFromTable('W', str(tmp_path), {'filename': ['w.dat', {}]}, {}, {})


def test_interpolates_period_and_direction(tmp_path):
    m = module(tmp_path)
    ship = {'Lpp_m': 100.0}
    env = {'waveHs_m': 2.0, 'waveTp_s': 8.0, 'mainwavedir_deg': 0.0}
    F, M = m.calc({}, ship, env, {})
    assert F[0] == pytest.approx(-75 * 4)                 # halfway between Tp 6 and 10
    env['waveTp_s'] = 20.0
    assert m.calc({}, ship, env, {})[0][0] == pytest.approx(-50 * 4)   # constant beyond the table
    env.update(waveTp_s=8.0, mainwavedir_deg=45.0)
    F, M = m.calc({}, ship, env, {})
    assert F[0] == pytest.approx(-0.5 * 75 * 4) and F[1] == pytest.approx(0.5 * 1000 * 4)
    # moment: table value about Lpp/2 plus the force at Lpp/2 about the origin
    assert M[2] == pytest.approx(0.5 * 2000 * 4 + 50 * F[1])
    env['mainwavedir_deg'] = 315.0                         # periodic between 270 and 360 (= 0)
    F, M = m.calc({}, ship, env, {})
    assert F[1] == pytest.approx(-0.5 * 1000 * 4)
