"""Median roof height of the buildings around a base station of the Chicago scene (Section on the simulation setup).

Each building of the scene is a set of PLY meshes named <building>-itu_<material>.ply; the ground is ground.ply.
The roof height of a building is the largest vertex height of its meshes above the building bases (z = 0). A building is within the radius
if any of its vertices lies within that horizontal distance of the base station.

usage: CHICAGO_DIR=... python full/roof_heights.py [bs_id=2] [radius_m=200] [out.json]
"""
import glob, json, os, re, sys
import numpy as np


def read_ply_vertices(path):
    with open(path, 'rb') as f:
        n, props, in_vertex = None, [], False
        while True:
            line = f.readline().decode('ascii', 'replace').strip()
            if line.startswith('format') and 'binary_little_endian' not in line:
                raise ValueError(f'{path}: only binary little-endian PLY is handled')
            if line.startswith('element'):
                in_vertex = line.startswith('element vertex')
                if in_vertex:
                    n = int(line.split()[-1])
            elif line.startswith('property') and in_vertex:
                if line.split()[1] != 'float':
                    raise ValueError(f'{path}: only float vertex properties are handled')
                props.append(line.split()[-1])
            if line == 'end_header':
                break
        V = np.frombuffer(f.read(4 * len(props) * n), dtype='<f4').reshape(n, len(props))
        return V[:, [props.index('x'), props.index('y'), props.index('z')]].astype(float)


def main():
    S = os.environ['CHICAGO_DIR']
    bs_id = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    R = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
    cfg = json.load(open(os.path.join(S, 'scene_config.json')))
    bs = np.array([b for b in cfg['base_stations'] if b['bs_id'] == bs_id][0]['position'], float)
    blds = {}
    for p in sorted(glob.glob(os.path.join(S, 'meshes', '*-itu_*.ply'))):
        name = re.sub(r'-itu_.*$', '', os.path.basename(p))
        blds.setdefault(name, []).append(read_ply_vertices(p))
    # heights are measured from the building bases, which all sit at the lowest building vertex (z = 0 in this scene);
    # the ground mesh is a slightly tilted plane and is not used as the reference
    z0 = float(min(np.vstack(vs)[:, 2].min() for vs in blds.values()))
    roof, dmin = {}, {}
    for name, vs in blds.items():
        V = np.vstack(vs)
        roof[name] = float(V[:, 2].max() - z0)
        dmin[name] = float(np.min(np.hypot(V[:, 0] - bs[0], V[:, 1] - bs[1])))
    near = sorted(n for n in blds if dmin[n] <= R)
    host = min(blds, key=lambda n: dmin[n])
    out = {'bs_id': bs_id, 'bs_height_m': float(bs[2] - z0), 'radius_m': R, 'reference_z': z0,
           'n_buildings_scene': len(blds), 'n_buildings_within_radius': len(near),
           'median_roof_height_m': float(np.median([roof[n] for n in near])),
           'host_building': host, 'host_roof_height_m': roof[host]}
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 3:
        json.dump(out, open(sys.argv[3], 'w'), indent=1)


if __name__ == '__main__':
    main()
