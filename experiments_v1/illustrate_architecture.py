"""Architecture diagram of the airfreight package (figure, not data).

Left to right, the workflow of the planning and operating tool: the inputs (city case,
demand and costs) feed the service plan (zoning, analytical core, hub siting), whose
radii and hubs drive daily operation (dispatch, drone simulator, trucks). Below, the
research layer: the experiments of Section 5 reuse the same engines, and their
comparison of predicted and realized results feeds back into the analytical core.
Module names omit the ``airfreight.`` prefix.

Run: .venv/bin/python experiments_v1/illustrate_architecture.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
INK, GREY, MONO = '#263d51', '#6b7680', '#55606a'
FILL = {'in': '#f3f0e8', 'plan': '#dfe9f2', 'op': '#e3eedf', 'res': '#f6f3fa'}
EDGE = {'in': '#b5aa8f', 'plan': '#2f6b9a', 'op': '#5f9150', 'res': '#8a78a8'}


def frame(ax, x, y, w, h, kind, title, command=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.015',
                                facecolor='none', edgecolor=EDGE[kind], lw=1.0, ls=(0, (4, 3))))
    ax.text(x + .012, y + h - .022, title, ha='left', va='center', weight='bold', color=EDGE[kind], fontsize=9)
    if command:
        ax.text(x + w - .012, y + h - .022, command, ha='right', va='center', family='monospace', fontsize=7.3,
                color=EDGE[kind])


def box(ax, x, y, w, h, kind, title, module, lines):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.006,rounding_size=0.01',
                                facecolor=FILL[kind], edgecolor=EDGE[kind], lw=1.1))
    ax.text(x + w / 2, y + h - .018, title, ha='center', va='top', weight='bold', color=INK, fontsize=8.4)
    ax.text(x + w / 2, y + h - .046, module, ha='center', va='top', family='monospace', fontsize=7.2, color=MONO)
    ax.text(x + w / 2, y + h - .074, '\n'.join(lines), ha='center', va='top', fontsize=7.3, color='#333b42',
            linespacing=1.3)


def arrow(ax, a, b, text=None, color=GREY, rad=0., tx=None, ha='center'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=10, color=color, lw=1.1,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=1, shrinkB=1))
    if text:
        x, y = tx or ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        ax.text(x, y, text, fontsize=7, color=color, ha=ha, va='center', style='italic',
                bbox=dict(facecolor='white', edgecolor='none', pad=0.8))


fig, ax = plt.subplots(figsize=(9.6, 7.2))
ax.set(xlim=(0, 1.06), ylim=(0, 1))
ax.axis('off')

# --- Planning and operating tool -------------------------------------------------------------
ax.text(.01, .985, 'Planning and operating tool', ha='left', va='center', weight='bold', color=INK, fontsize=9.5)
ax.text(.99, .985, 'module names omit the airfreight. prefix', ha='right', va='center', fontsize=7, color=GREY,
        style='italic')

# Inputs.
frame(ax, .01, .30, .24, .655, 'in', 'Inputs', 'case')
box(ax, .025, .64, .21, .265, 'in', '1  Demand and costs', 'case, planner',
    ['stops: parcels and eligible', 'parcels per stop (stops.csv)', 'operating days (days/)',
     'costs and drones (inputs.json)'])
box(ax, .025, .345, .21, .265, 'in', '2  City case', 'case, city, sumonet',
    ['service area, truck depot', 'OpenStreetMap streets', 'measured road circuity', 'SUMO road network'])

# Service plan.
frame(ax, .285, .30, .325, .655, 'plan', '3  Service plan', 'plan')
box(ax, .30, .765, .295, .14, 'plan', 'Zoning', 'zoning',
    ['zones of roughly uniform density', '(SKATER; Supplement S6)'])
box(ax, .30, .51, .295, .215, 'plan', 'Analytical core', 'planner, clearance, params',
    ['cost model of each zone', 'inverse rule (Alg. 1) or two-radius rule', 'hub count and entry test',
     'baselines for comparison'])
box(ax, .30, .345, .295, .125, 'plan', 'Hub siting', 'hubs',
    ["Cooper's location-allocation", '(default) or hexagonal lattice'])
ax.text(.4475, .322, 'plan.json, hubs.csv, planning map (plotmap)', fontsize=6.6, color=EDGE['plan'],
        ha='center', va='center')

# Daily operation.
frame(ax, .645, .30, .345, .655, 'op', '4  Daily operation', 'simulate')
box(ax, .66, .765, .315, .14, 'op', 'Dispatch', 'planner, operation',
    ['each stop: drone, truck, or both,', 'by class radius and hub distance'])
box(ax, .66, .475, .15, .245, 'op', 'Drones', 'sim, energy',
    ['DroneFleet:', 'one parcel per', 'sortie, queues,', 'fleet per hub'])
box(ax, .825, .475, .15, .245, 'op', 'Trucks', 'routing, sim',
    ['Clarke-Wright', 'and 2-opt tours,', 'or driven in', 'SUMO (SumoRun)'])
box(ax, .66, .345, .315, .095, 'op', 'Daily cost', 'operation', [])
ax.text(.8175, .362, 'against trucks only; runs/', fontsize=7.3, color='#333b42', ha='center', va='center')

# Data flow into the service plan, through it, and into daily operation.
arrow(ax, (.235, .83), (.30, .83), 'stops', tx=(.2675, .845))
arrow(ax, (.235, .70), (.30, .69), 'costs', tx=(.2675, .715))
arrow(ax, (.235, .59), (.30, .615), 'circuity,\nline-haul', tx=(.2675, .652))
arrow(ax, (.4475, .765), (.4475, .725), color=EDGE['plan'])
ax.text(.455, .745, 'zones', fontsize=7, color=EDGE['plan'], style='italic', va='center')
arrow(ax, (.4475, .51), (.4475, .47), color=EDGE['plan'])
ax.text(.455, .49, 'hub count, radii', fontsize=7, color=EDGE['plan'], style='italic', va='center')
arrow(ax, (.595, .43), (.66, .80), 'plan:\nradii,\nhub sites', color=EDGE['plan'], tx=(.628, .62))
arrow(ax, (.735, .765), (.735, .72), color=EDGE['op'])
ax.text(.70, .7425, 'drone parcels', fontsize=6.8, color=EDGE['op'], style='italic', va='center', ha='center',
        bbox=dict(facecolor=FILL['op'], edgecolor='none', pad=0.3))
arrow(ax, (.90, .765), (.90, .72), color=EDGE['op'])
ax.text(.935, .7425, 'truck stops', fontsize=6.8, color=EDGE['op'], style='italic', va='center', ha='center',
        bbox=dict(facecolor=FILL['op'], edgecolor='none', pad=0.3))
arrow(ax, (.735, .475), (.735, .44), color=EDGE['op'])
arrow(ax, (.90, .475), (.90, .44), color=EDGE['op'])
# Each operating day's stops and the SUMO network bypass the plan and go to daily operation.
ax.plot([.13, .13, 1.004, 1.004], [.30, .272, .272, .835], color=GREY, lw=1.1, solid_capstyle='butt')
arrow(ax, (1.004, .835), (.975, .835), color=GREY)
arrow(ax, (1.004, .60), (.975, .60), color=GREY)
ax.text(1.008, .80, "day's\nstops", fontsize=6.8, color=GREY, style='italic', ha='left', va='center')
ax.text(1.008, .565, 'SUMO\nnetwork', fontsize=6.8, color=GREY, style='italic', ha='left', va='center')
ax.text(.56, .272, "from the inputs: each operating day's stops (days/) and the SUMO network", fontsize=7,
        color=GREY, style='italic', ha='center', va='center', bbox=dict(facecolor='white', edgecolor='none', pad=0.8))

# --- Research layer ---------------------------------------------------------------------------
frame(ax, .01, .015, .98, .215, 'res', 'Research use: experiments of Section 5', 'experiments_v1/')
box(ax, .025, .03, .225, .16, 'res', 'Two-class model', 'selective',
    ['convex coverage solver', 'with a certified bound'])
box(ax, .265, .03, .225, .16, 'res', 'Closed-form theory', 'ca, geometry',
    ['continuous approximation,', 'switching condition'])
box(ax, .505, .03, .225, .16, 'res', 'Amazon routes', 'lmrrc',
    ['calibration, stop removal,', 'replays on real routes'])
box(ax, .745, .03, .23, .16, 'res', 'Shared engines', 'clearance, routing, sim',
    ['predicted against realized', 'savings, entry, feasibility'])
# Feedback: discrepancies revise the analytical core.
ax.plot([.2675, .2675], [.23, .525], color=EDGE['res'], lw=1.2, ls=(0, (3, 2)))
arrow(ax, (.2675, .525), (.30, .525), color=EDGE['res'])
ax.text(.275, .25, 'discrepancies revise the model', fontsize=7, color=EDGE['res'], style='italic',
        ha='left', va='center', bbox=dict(facecolor='white', edgecolor='none', pad=0.6))

for ext in ('pdf', 'png'):
    fig.savefig(ROOT / f'figures/airfreight_architecture.{ext}', dpi=220, bbox_inches='tight')
