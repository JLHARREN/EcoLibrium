import numpy as np
import pytest

import utils.waves as waves

FREQS = [0.3, 0.4, 0.5]
HEADINGS = [0.0, 90.0, 180.0]
SPEEDS = [0.0, 4.0]
AMPLITUDES = [1.0, 10.0]


def value(col, a, v, mu, w):
    '''unique, reproducible value for every entry of the synthetic file'''
    return col*1000 + a*100 + v*10 + mu/10 + w


def write_file(path, order):
    lines = [
        '# Uthlande results: Nonlinear drift forces RAO according to HSVA procedure.',
        f'# {len(FREQS)} =number of angular wave frequencies (omega); in rad / s',
        '# ' + ' '.join(str(f) for f in FREQS),
        f'# {len(HEADINGS)} =number of directions (angle between ship course and seaway direction, mu); in degrees',
        '# ' + ' '.join(str(h) for h in HEADINGS),
        f'# {len(SPEEDS)} =number of speeds (v); in knots',
        '# ' + ' '.join(str(s) for s in SPEEDS),
        f'# {len(AMPLITUDES)} =number of roll amplitudes (a); in degrees',
        '# ' + ' '.join(str(a) for a in AMPLITUDES),
        '',
    ]
    for n, (a, v, mu) in enumerate(order):
        lines += [f'# data set no {n}', f'# {mu} = mu', f'# {v} = v', f'# {a} = a', '# 0.0 = hw']
        for w in FREQS:
            lines.append(f'{w} {value(1,a,v,mu,w)} {value(2,a,v,mu,w)} {value(3,a,v,mu,w)}')
        lines.append('')
    path.write_text('\n'.join(lines))


@pytest.fixture
def rao_file(tmp_path):
    # data sets deliberately not in the usual order
    order = [(a, v, mu) for v in SPEEDS for mu in reversed(HEADINGS) for a in AMPLITUDES]
    path = tmp_path / 'raoDriftForces.dat'
    write_file(path, order)
    return str(path)


@pytest.mark.parametrize('amplitude', [None, 1.0, 10.0])
def test_reads_all_data_sets_by_their_labels(rao_file, amplitude):
    X, Y, N, speeds, freqs, headings = waves.reading_added_resistance(rao_file, amplitude)
    a = AMPLITUDES[0] if amplitude is None else amplitude

    assert speeds == SPEEDS and freqs == FREQS and headings == HEADINGS
    assert X.shape == (len(SPEEDS), len(FREQS), len(HEADINGS))
    for s, v in enumerate(SPEEDS):
        for f, w in enumerate(FREQS):
            for h, mu in enumerate(HEADINGS):
                assert X[s, f, h] == pytest.approx(value(1, a, v, mu, w))
                assert Y[s, f, h] == pytest.approx(value(2, a, v, mu, w))
                assert N[s, f, h] == pytest.approx(value(3, a, v, mu, w))


def test_unknown_roll_amplitude_is_an_error(rao_file):
    with pytest.raises(ValueError, match='roll amplitude 5.0'):
        waves.reading_added_resistance(rao_file, 5.0)
