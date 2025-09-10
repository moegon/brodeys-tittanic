import argparse
import os
import ezdxf
import trimesh
import shapely.geometry as geom
import shapely.ops as ops
from shapely.geometry import LineString, Polygon

def load_polylines_from_dxf(path, layer_filter=None):
    doc = ezdxf.readfile(path)
    msp = doc.modelspace()
    layers = {}
    for e in msp:
        try:
            etype = e.dxftype()
        except Exception:
            continue
        if etype in ('LWPOLYLINE', 'POLYLINE'):
            layer = getattr(e, 'dxf', {}).get('layer', '0') if hasattr(e, 'dxf') else '0'
            if layer_filter and layer not in layer_filter:
                continue
            if etype == 'LWPOLYLINE':
                pts = [(p[0], p[1]) for p in e.get_points()]
                closed = bool(e.closed)
            else:
                pts = [(v.x, v.y) for v in e.vertices()]
                closed = getattr(e, 'is_closed', False)
            layers.setdefault(layer, []).append((pts, closed))
    return layers

def poly_or_buffer(pts, closed, buffer_amount=0.01):
    if closed and len(pts) >= 3:
        try:
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_valid and not poly.is_empty:
                return poly
        except Exception:
            pass
    # fallback: create a buffered LineString
    try:
        ls = LineString(pts)
        poly = ls.buffer(buffer_amount, cap_style=2, join_style=2)
        return poly
    except Exception:
        return None

def build_scene_from_layers(layers_dict, height=2.5, max_polys_per_layer=200, simplify_tol=0.0):
    meshes = []
    for layer, items in layers_dict.items():
        count = 0
        for pts, closed in items:
            if count >= max_polys_per_layer:
                break
            poly = poly_or_buffer(pts, closed, buffer_amount=0.02)
            if poly is None or poly.is_empty:
                continue
            # simplify to reduce vertex count and triangulation cost
            if simplify_tol and simplify_tol > 0.0:
                try:
                    poly = poly.simplify(simplify_tol, preserve_topology=True)
                except Exception:
                    pass
            try:
                mesh = trimesh.creation.extrude_polygon(poly, height)
                mesh.metadata = {"layer": layer}
                meshes.append(mesh)
                count += 1
            except Exception as e:
                # try a simpler fallback: triangulate polygon into triangles and make thin prisms
                try:
                    triangles = trimesh.triangles.triangulate_polygon(poly)
                    for tri in triangles:
                        tmesh = trimesh.creation.extrude_polygon(geom.Polygon(tri), height)
                        tmesh.metadata = {"layer": layer}
                        meshes.append(tmesh)
                        count += 1
                        if count >= max_polys_per_layer:
                            break
                except Exception:
                    continue
    if not meshes:
        return None
    scene = trimesh.util.concatenate(meshes)
    return scene

def main():
    parser = argparse.ArgumentParser(description='Convert DXF to GLB for AR viewing')
    parser.add_argument('--dxf', required=True, help='Input DXF file')
    parser.add_argument('--out', default='output.glb', help='Output glb filename')
    parser.add_argument('--height', type=float, default=2.5, help='Extrusion height (meters)')
    parser.add_argument('--layer', action='append', help='Include only these layers (can be repeated)')
    parser.add_argument('--max-polys', type=int, default=200, help='Max polygons per layer to process')
    parser.add_argument('--simplify-tol', type=float, default=0.0, help='Tolerance for polygon simplification before extrusion')
    args = parser.parse_args()

    if not os.path.exists(args.dxf):
        print('DXF not found:', args.dxf)
        return

    layers = load_polylines_from_dxf(args.dxf, layer_filter=args.layer)
    scene = build_scene_from_layers(layers, height=args.height, max_polys_per_layer=args.max_polys, simplify_tol=args.simplify_tol)
    if scene is None:
        print('No geometry produced.')
        return

    # export as binary glTF (GLB)
    out_path = args.out
    try:
        scene.export(out_path, file_type='glb')
        print('GLB written:', out_path)
    except Exception as e:
        print('Export failed:', e)

if __name__ == '__main__':
    main()
