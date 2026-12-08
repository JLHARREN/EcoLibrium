'''
Top view force diagrams at the limiting condition of each envelope direction:
hull outline, thruster force vectors at the thrusters, environmental loads at
their centre of effort, and where wind, waves and current come from.
Written by the envelope run as results_<config>/topview_all.pdf (one page per direction).

Screen: bow up, port to the left (x_screen = -y, y_screen = x; x from the aft perpendicular).
Environmental loads point at their point of action (on the centre line at x = Mz/Fy about the
aft perpendicular, slightly staggered so they do not hide each other; with no side force at
Lpp/2, the remaining yaw moment in the legend); thruster forces start at the thruster.

20261208 moved from data/testcases/lone/plot_topview.py into the envelope output
'''
import xml.etree.ElementTree as ET

import numpy as np

import inout.readconfig   # noqa: F401  load before the force modules
import force_modules.thrusters as thrusters
import force_modules.current_drag_element as cde

INK, INK2, HULL, HULLEDGE = '#1f1f1f', '#6b6b6b', '#f3f3f3', '#9a9a9a'
THR = '#257de0'                                   # all thrusters
ENVCOL = ['#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']


def main_dimensions(configfile):
    '''Lpp, Loa, B from the <ship> section (Loa and B estimated if missing)'''
    s = {e.tag: e.text for e in ET.parse(configfile).getroot().find('ship')}
    lpp = float(s.get('Lpp_m', 100.0))
    loa = float(s.get('Loa_m', 1.05 * lpp))
    b = float(s.get('B_m', lpp / 6.0))
    return lpp, loa, b


def plot_topview(df, force_modules, configfile, filename, title=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Polygon, FancyArrow, Rectangle

    LPP, LOA, B = main_dimensions(configfile)
    fm = force_modules
    names = [n for n in fm if f'{n}.Fx_kN' in df]
    thr_names = [n for n in names if isinstance(fm[n], thrusters.Thruster)]
    point_names = [n for n in names if isinstance(fm[n], cde.CurrentDragElement)]
    env_names = [n for n in names if n not in thr_names]
    env_color = {n: ENVCOL[i % len(ENVCOL)] for i, n in enumerate(env_names)}

    # one force scale for all directions: largest vector 85 m long (scaled with Lpp 150 m)
    fmax = max(max(np.hypot(df[f'{n}.Fx_kN'], df[f'{n}.Fy_kN']).max() for n in names), 1e-6)
    SCALE = 85.0 / fmax * LPP / 150.0
    R = LPP / 150.0          # drawing size factor

    def to_screen(x, y):
        return -y, x

    def hull_outline():
        stern, bow = -(LOA - LPP) * 0.45, LOA - (LOA - LPP) * 0.45
        hb = B / 2
        xs = np.linspace(stern + 0.6 * LPP, bow, 30)
        t = (xs - xs[0]) / (bow - xs[0])
        ys = hb * np.sqrt(np.clip(1 - t**2.2, 0, 1))
        side = [(stern, hb * 0.8), (stern + 6 * R, hb)] + list(zip(xs, ys))
        pts = side + [(x, -y) for x, y in reversed(side)]
        return [to_screen(x, y) for x, y in pts]

    def arrow(ax, x, y, fx, fy, color, width=1.6, z=3, head_at_point=False, shift=0.0):
        sx, sy = to_screen(x, y)
        dx, dy = -fy * SCALE, fx * SCALE
        L = np.hypot(dx, dy)
        if L < 0.5 * R:
            return sx, sy
        if shift:
            sx, sy = sx - dy / L * shift, sy + dx / L * shift
        if head_at_point:
            sx, sy = sx - dx, sy - dy
        w = width * R
        ax.add_patch(FancyArrow(sx, sy, dx, dy, width=w, head_width=4.5 * w / 1.6,
                                head_length=5.0 * R, length_includes_head=True, color=color, lw=0, zorder=z))
        return sx + dx, sy + dy

    def direction_marker(ax, d_from, r, color, text):
        a = np.radians(d_from)
        cx, cy = 0.0, LPP / 2
        x0, y0 = cx + r * np.sin(a), cy + r * np.cos(a)
        x1, y1 = cx + (r - 16 * R) * np.sin(a), cy + (r - 16 * R) * np.cos(a)
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=2, mutation_scale=14))
        ax.text(cx + (r + 8 * R) * np.sin(a), cy + (r + 8 * R) * np.cos(a), text, color=INK, fontsize=7.5,
                ha='center', va='center')

    def draw(row):
        fig, ax = plt.subplots(figsize=(8.5, 9.5))
        ax.set_aspect('equal')
        ax.add_patch(Polygon(hull_outline(), closed=True, fc=HULL, ec=HULLEDGE, lw=1.2, zorder=1))
        ax.plot([0, 0], [-10 * R, LOA], color='#d0d0d0', lw=0.8, ls=(0, (6, 4)), zorder=1)
        ax.text(-B / 2 - 3 * R, LPP * 0.62, 'PORT', ha='right', va='center', fontsize=8, color=INK2, rotation=90)
        ax.text(B / 2 + 3 * R, LPP * 0.62, 'STBD', ha='left', va='center', fontsize=8, color=INK2, rotation=90)

        for n in thr_names:
            m = fm[n]
            x, y = m.loc[0], m.loc[1]
            sx, sy = to_screen(x, y)
            ax.plot(sx, sy, 'o', ms=6, mfc='white', mec=INK, mew=1.2, zorder=4)
            tx, ty = arrow(ax, x, y, row[f'{n}.Fx_kN'], row[f'{n}.Fy_kN'], THR, width=1.8, z=5)
            u = row[f'{n}.u']
            lab = f'{n} {abs(u)*100:.0f}%' + \
                (' astern' if u < -1e-3 and isinstance(m, thrusters.AzimuthThruster) else '')
            off = np.array([tx - sx, ty - sy])
            off = 6 * R * off / max(np.hypot(*off), 1e-9) if np.hypot(*off) > R else np.array([8 * R, 0])
            ax.text(tx + off[0], ty + off[1], lab, fontsize=8, color=INK, ha='center', va='center', zorder=6,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))

        leg = []
        for k, n in enumerate(env_names):
            fx, fy, mz = row[f'{n}.Fx_kN'], row[f'{n}.Fy_kN'], row[f'{n}.Mz_kNm']
            extra = ''
            if n in point_names:
                x, y = fm[n].loc[0], fm[n].loc[1]
                sx, sy = to_screen(x, y)
                ax.add_patch(Rectangle((sx - 2.5 * R, sy - 2.5 * R), 5 * R, 5 * R, fc='white', ec=INK, lw=1.0, zorder=6))
                ax.text(sx - 5 * R, sy, n.lower(), ha='right', va='center', fontsize=7.5, color=INK)
                hx, hy = to_screen(x, np.sign(y) * B / 2)
                ax.plot([hx, sx], [hy, sy], color=INK2, lw=1, ls=(0, (3, 2)), zorder=2)
            else:
                y = 0.0
                if abs(fy) > 1.0:
                    x = float(np.clip(mz / fy, -10 * R, LOA + 10 * R))
                else:
                    x = LPP / 2
                    rest = mz - x * fy
                    if abs(rest) > 10:
                        extra = f', N {rest:+.0f} kNm'
            arrow(ax, x, y, fx, fy, env_color[n], width=2.2, z=3, head_at_point=True,
                  shift=0.0 if n in point_names else (k - (len(env_names) - 1) / 2) * 3.5 * R)
            leg.append((env_color[n], f'{n}: {np.hypot(fx, fy):.0f} kN{extra}'))

        direction_marker(ax, row['dir_deg'], 118 * R, env_color.get('Wind', INK2), f'wind\n{row["wind_kn"]:.1f} kn')
        direction_marker(ax, row['wave_dir_deg'], 98 * R, env_color.get('Waves', INK2), f'waves\nHs {row["Hs_m"]:.1f} m')
        same = row['current_dir_deg'] % 360 == row['wave_dir_deg'] % 360
        direction_marker(ax, row['current_dir_deg'], (60 if same else 78) * R, env_color.get('Current', INK2),
                         f'current\n{row["current_kn"]:.1f} kn')

        F = np.array([sum(row[f'{n}.Fx_kN'] for n in names), sum(row[f'{n}.Fy_kN'] for n in names)])
        M = sum(row[f'{n}.Mz_kNm'] for n in names)
        handles = [plt.Line2D([], [], color=THR, lw=3, label='thrusters (utilisation of available thrust)')]
        handles += [plt.Line2D([], [], color=c, lw=3, label=t) for c, t in leg]
        ax.legend(handles=handles, loc='lower left', fontsize=7.5, frameon=False, bbox_to_anchor=(0.0, -0.02))
        bar = 100.0 if fmax > 150 else 50.0
        ax.add_patch(FancyArrow(60 * R, -40 * R, bar * SCALE, 0, width=1.2 * R, head_width=0, head_length=0, color=INK))
        ax.text(60 * R + bar * SCALE / 2, -44 * R, f'{bar:.0f} kN', ha='center', va='top', fontsize=8, color=INK)
        ax.text(60 * R, -54 * R, f'sum: Fx {F[0]:+.1f} kN, Fy {F[1]:+.1f} kN, Mz {M:+.0f} kNm',
                fontsize=7.5, color=INK2)
        ax.set_xlim(-135 * R, 135 * R)
        ax.set_ylim(-60 * R, 215 * R)
        ax.axis('off')
        head = f'Wind from {row["dir_deg"]:.0f} deg: limiting wind {row["wind_kn"]:.1f} kn' + \
               ('' if row['feasible'] else '  (NOT feasible)')
        ax.set_title((title + '\n' if title else '') + head, fontsize=10, color=INK, loc='left')
        fig.tight_layout()
        return fig

    with PdfPages(filename) as pdf:
        for _, row in df.iterrows():
            fig = draw(row)
            pdf.savefig(fig)
            plt.close(fig)
