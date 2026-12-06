"""SUMO GUI snapshot of the inverse parcel-count rule (package figure).

Rebuilds one district of the six-city replay (exp25; Paris, first draw), applies
the inverse-rule radii, and runs it in sumo-gui: the delivery tours to the
remaining addresses are SUMO vehicles with explicit stops, and DroneFleet flies
the drone parcels from the hub, drawn as points of interest with trails and the
package's live legend. Drone trails accumulate, so each picture shows every
sortie flown so far. For the picture, drones start at time zero instead of
after the supply arrives. Screenshots are saved to figures/.

Needs a display (sumo-gui). Run: .venv/bin/python experiments_v1/exp31_gui_snapshot.py
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight.hubs import HubNetwork
from airfreight.sim import DroneFleet, SumoRun
from exp25_city_rule_sumo import add_routes, amazon_classes, make_district, plan_radii, scenario

CITY, REPLICATE = 'paris', 0
SHOTS_S = [3600, 7200]


class RouteTrucks:
    """Adapter so SumoRun can mark and count route-file delivery vehicles."""

    def __init__(self, metadata, parcels):
        self.meta = [m for m in metadata if m['kind'] == 'delivery']
        self.trucks = [SimpleNamespace(vid=m['id']) for m in self.meta]
        self.stop_parcels = {m['id']: [int(parcels[i]) for i in m['address_indices']] for m in self.meta}
        self.served = {m['id']: 0 for m in self.meta}
        self.arrived: set[str] = set()

    def step(self, traci):
        live = set(traci.vehicle.getIDList())
        self.arrived |= set(traci.simulation.getArrivedIDList())
        for vid, counts in self.stop_parcels.items():
            if vid in self.arrived:
                self.served[vid] = sum(counts)
            elif vid in live:
                remaining = len(traci.vehicle.getStops(vid))
                self.served[vid] = sum(counts[:len(counts) - remaining])

    def result(self):
        offered = sum(sum(c) for c in self.stop_parcels.values())
        served = sum(self.served.values())
        return dict(parcels_served=served, parcels_offered=offered, parcels_unassigned=0,
                    stops_skipped_unreachable=0, completed=served == offered)


def main():
    classes = amazon_classes()
    d = make_district(CITY, REPLICATE, classes)
    sc = scenario(float(np.linalg.norm(d['depot'] - d['hub'])))
    radii, predicted, _ = plan_radii(classes, sc)
    r = radii['inverse_rule'][d['cls']]
    dist = np.linalg.norm(d['xy'] - d['hub'], axis=1)
    served = (dist <= r) & (r > 0) & (d['eligible'] > 0)
    air = np.where(served, d['eligible'], 0)
    ground = d['parcels'] - air
    root = ET.Element('routes')
    ET.SubElement(root, 'vType', id='van', vClass='delivery', length='6.5', maxSpeed='22', speedFactor='1', sigma='0')
    meta = add_routes(root, d, sc, ground, 'delivery')
    tmp = Path(tempfile.mkdtemp(prefix='airfreight-gui-'))
    rou = tmp / 'routes.rou.xml'
    ET.ElementTree(root).write(rou, encoding='utf-8', xml_declaration=True)
    points = np.repeat(d['xy'], air, axis=0)
    fleet = DroneFleet(sc, HubNetwork(d['hub'][None, :], np.zeros(len(points), dtype=int)), points, dt=1.,
                       seed=d['seed'])
    fleet.launch_fleet(fleet.size_fleet())
    print(f"{d['name']}: {int(served.sum())} addresses served by drone ({int(air.sum())} parcels), "
          f"{int(np.count_nonzero(ground))} truck stops, {len(meta)} tours, {len(fleet.drones)} drones")

    run = SumoRun(d['path'], route_files=[rou], gui=True, delay_ms=0, trails=True, trail_alpha=.8, trail_reset_per_sortie=False,
                  trail_max_points=6000, trail_min_move_m=25.,
                  legend=True, legend_corner='bottom-right', legend_height_frac=.55, quit_on_end=True)
    run.start()
    run.attach_depot(d['depot'])
    run.attach_drones(fleet)
    trucks = RouteTrucks(meta, d['parcels'])
    run.attach_trucks(trucks)
    run.attach_legend(f"{d['name']}, inverse rule")
    run.focus(centre_xy_km=d['hub'] + [.35, -.62], span_m=7800)
    t = 0
    for shot in SHOTS_S:
        while t < shot:
            run.step()
            trucks.step(run.traci)
            t += 1
        out = ROOT / 'figures' / f'airfreight_gui_{CITY}_{shot // 60}min.png'
        run.screenshot(out)
        t += 5
        print('saved', out)
    run.stop()


if __name__ == '__main__':
    main()
