import io
import os
import math
import requests
import fitz  # PyMuPDF
import ezdxf
import shapely.geometry as sg
import shapely.ops as so
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import argparse
import json
import sys

PLANS_URL = "https://titanic-cad-plans.website/titanic-plans/"  # landing page (for reference)
PDF_URL = "https://titanic-cad-plans.website/wp-content/uploads/2025/03/Titanic-Plans-Set.pdf"  # example path (may change over time)
LOCAL_PDF = "Titanic-Plans-Set.pdf"

# Pages of interest in the 9-page set (0-indexed):
# 2: plan views of upper decks, underbody, fwd/aft elevations (per site description)
# 5: Boat & A deckhouses (plan/elevations)
# 6: B deckhouses, well decks, docking bridge
TARGET_PAGES = [2, 5, 6]

# Real-world reference length options (feet or meters):
# Titanic overall length: 882 ft 9 in ≈ 882.75 ft = 269.06 m
DEFAULT_REAL_LENGTH = 269.06  # meters (edit to 882.75 if you prefer feet)

# Units toggle
UNITS = "m"  # or "ft"

def download_pdf():
    if os.path.exists(LOCAL_PDF):
        return LOCAL_PDF
    # Robust fetch: follow redirects and save
    print("Downloading plan set...")
    r = requests.get(PDF_URL, timeout=60)
    r.raise_for_status()
    with open(LOCAL_PDF, "wb") as f:
        f.write(r.content)
    print(f"Saved to {LOCAL_PDF}")
    return LOCAL_PDF

def page_drawings_to_polylines(page):
    """
    Extract vector drawings (strokes) as polylines from a PDF page using PyMuPDF.
    Returns list of ([(x,y), ...], stroke_width) in page coordinate space.
    """
    lines = []
    for d in page.get_drawings():
        # d is a dict; 'items' include path segments; 'path' more compact in newer PyMuPDF
        # We’ll reconstruct polylines from 'items'.
        path = []
        current_poly = []
        for item in d["items"]:
            itype = item[0]
            if itype == "l":  # line
                p1 = item[1]
                p2 = item[2]
                if not current_poly:
                    current_poly = [(p1.x, p1.y), (p2.x, p2.y)]
                else:
                    last = current_poly[-1]
                    if (abs(last[0]-p1.x) < 1e-6 and abs(last[1]-p1.y) < 1e-6):
                        current_poly.append((p2.x, p2.y))
                    else:
                        # start a new segment
                        lines.append((current_poly, d.get("line_width", 0.2)))
                        current_poly = [(p1.x, p1.y), (p2.x, p2.y)]
            elif itype == "c":  # curve (Bezier) -> approximate with short segments
                p1, p2, p3 = item[1], item[2], item[3]
                # simple subdivision to polyline
                segs = 16
                if not current_poly:
                    # Need a start; fallback to previous end if any
                    pass
                last = current_poly[-1] if current_poly else (p1.x, p1.y)
                def bez(t, a, b, c, d):
                    return ((1-t)**3)*a + 3*((1-t)**2)*t*b + 3*(1-t)*(t**2)*c + (t**3)*d
                x0, y0 = last
                for i in range(1, segs+1):
                    t = i / segs
                    x = bez(t, x0, p1.x, p2.x, p3.x)
                    y = bez(t, y0, p1.y, p2.y, p3.y)
                    if not current_poly:
                        current_poly = [(x0, y0)]
                    current_poly.append((x, y))
            elif itype == "re":  # rectangle
                r = item[1]
                # fitz.Rect may expose x0,y0,x1,y1
                x0 = getattr(r, 'x0', getattr(r, 'x', 0))
                y0 = getattr(r, 'y0', getattr(r, 'y', 0))
                x1 = getattr(r, 'x1', x0 + getattr(r, 'w', 0))
                y1 = getattr(r, 'y1', y0 + getattr(r, 'h', 0))
                poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
                lines.append((poly, d.get("line_width", 0.2)))
            elif itype == "m":  # move
                # close existing poly
                if current_poly:
                    lines.append((current_poly, d.get("line_width", 0.2)))
                    current_poly = []
            # ignore fill-only for now; focusing on strokes
        if current_poly:
            lines.append((current_poly, d.get("line_width", 0.2)))
    return lines

def interactive_scale_reference(img, title="Click two points defining known length; close when done"):
    """
    Show a rasterized preview of the page to select two points for scaling.
    Returns pixel coords (x1,y1),(x2,y2) in display space.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(img, cmap="gray", origin="upper")
    ax.set_title(title)
    pts = []
    def onclick(event):
        if event.xdata is not None and event.ydata is not None:
            pts.append((event.xdata, event.ydata))
            ax.plot(event.xdata, event.ydata, 'ro')
            fig.canvas.draw()
    cid = fig.canvas.mpl_connect('button_press_event', onclick)
    plt.show()
    fig.canvas.mpl_disconnect(cid)
    if len(pts) < 2:
        raise RuntimeError("Need two points for scaling.")
    return pts[0], pts[1]

def rasterize_page(page, dpi=200):
    # Render for on-screen picking only
    mat = fitz.Matrix(dpi/72.0, dpi/72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    import numpy as np
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    # Convert to grayscale without requiring OpenCV; use luminosity if RGB
    if img.ndim == 3 and img.shape[2] >= 3:
        # luminosity: 0.299 R + 0.587 G + 0.114 B
        r = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        b = img[:, :, 2].astype(np.float32)
        gray = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.uint8)
        return gray
    elif img.ndim == 2:
        return img
    else:
        # fallback: collapse channels
        return img[:, :, 0]
    return img

def raster_to_polylines(page, dpi=300, thresh=200, min_area=100):
    """Fallback: rasterize page and trace contours to polylines using OpenCV."""
    try:
        import cv2
        import numpy as np
    except Exception as e:
        raise RuntimeError('OpenCV required for raster-to-vector fallback: pip install opencv-python')

    img = rasterize_page(page, dpi=dpi)
    if img is None:
        return []
    # Ensure uint8
    arr = np.array(img, dtype=np.uint8)
    # Threshold: invert so strokes become white on black
    _, bw = cv2.threshold(arr, thresh, 255, cv2.THRESH_BINARY_INV)
    # Find contours
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    s = dpi / 72.0
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        # approximate contour to simplify
        epsilon = max(1.0, 0.01 * cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        poly = []
        for p in approx:
            x, y = float(p[0][0]), float(p[0][1])
            # convert pixel coords back to PDF points
            px = x / s
            py = y / s
            poly.append((px, py))
        if len(poly) >= 2:
            lines.append((poly, 0.2))
    return lines

def transform_polylines(polys, matrix):
    # matrix is 2x3 affine [ [a,b,tx], [c,d,ty] ]
    out = []
    for poly, w in polys:
        newp = []
        for x, y in poly:
            nx = matrix[0][0]*x + matrix[0][1]*y + matrix[0][2]
            ny = matrix[1][0]*x + matrix[1][1]*y + matrix[1][2]
            newp.append((nx, ny))
        out.append((newp, w))
    return out

def compute_scale_from_clicks(page, p1, p2, real_length, units="m", dpi=200):
    """
    Map from page coordinates to real units via user clicks in rendered space.
    """
    # Convert click points in raster space back to page space:
    # Rendering used mat = Matrix(sx, sy) with sx=sy=dpi/72
    s = dpi / 72.0
    x1, y1 = p1[0]/s, p1[1]/s
    x2, y2 = p2[0]/s, p2[1]/s
    page_dist = math.hypot(x2 - x1, y2 - y1)  # in PDF points (1/72 in)
    # Scale factor to map PDF points to real units:
    # 1 PDF point = 1/72 inch = 0.0254/72 meters ≈ 0.000352777... m
    pt_to_m = 0.0254 / 72.0
    page_dist_m = page_dist * pt_to_m
    scale = real_length / page_dist_m  # multiply coordinates (in meters)
    # Build affine: first convert PDF points -> meters, then scale align along same axis
    # We won't rotate based on clicks; the DXF can keep original orientation.
    a = pt_to_m * scale
    matrix = [[a, 0.0, 0.0],
              [0.0, a, 0.0]]
    unit_name = "meters" if units == "m" else "feet"
    print(f"Derived uniform scale: {a:.6f} {unit_name} per PDF point")
    return matrix

def write_dxf(polys_by_layer, out_path="titanic_decks.dxf"):
    doc = ezdxf.new(dxfversion="R2018")
    msp = doc.modelspace()
    # polys_by_layer: { layer_name: { 'polys': [(poly,w),...], 'style': {color, lineweight, closed} } }
    for layer, entry in polys_by_layer.items():
        if isinstance(entry, dict) and 'polys' in entry:
            polys = entry['polys']
            style = entry.get('style', {})
        else:
            # old format: list of polys
            polys = entry
            style = {}
        if layer not in doc.layers:
            color = style.get('color', 7)
            doc.layers.new(name=layer, dxfattribs={"color": int(color)})
        else:
            # update color if provided
            if 'color' in style:
                try:
                    doc.layers.get(layer).dxf.color = int(style.get('color', 7))
                except Exception:
                    pass
        for poly, w in polys:
            if len(poly) >= 2:
                attribs = {"layer": layer}
                if style.get('lineweight') is not None:
                    try:
                        attribs['lineweight'] = int(style['lineweight'])
                    except Exception:
                        pass
                closed = bool(style.get('closed', False))
                msp.add_lwpolyline(poly, dxfattribs={**attribs, "closed": closed})
    doc.saveas(out_path)
    print(f"DXF saved: {out_path}")

def classify_layers(polys, page_number):
    """
    Very simple heuristic: split the page into horizontal bands for decks.
    You’ll get an interactive preview and can enter y‑ranges per deck.
    """
    # Build preview
    segments = []
    for poly, _ in polys:
        for (x1, y1), (x2, y2) in zip(poly[:-1], poly[1:]):
            segments.append([(x1, y1), (x2, y2)])
    fig, ax = plt.subplots(figsize=(10, 6))
    lc = LineCollection(segments, colors='k', linewidths=0.3)
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_title(f"Page {page_number+1}: Roughly note Y ranges for each deck band (PDF coord space)")
    plt.show()

    print("Enter deck bands as: NAME y_min y_max (blank line to finish). Example: BOAT_DECK 100 250")
    layers = {}
    while True:
        line = input("> ").strip()
        if not line:
            break
        parts = line.split()
        if len(parts) != 3:
            print("Format: NAME y_min y_max")
            continue
        name, y0, y1 = parts[0], float(parts[1]), float(parts[2])
        layers[name] = (min(y0, y1), max(y0, y1))

    assigned = {k: [] for k in layers.keys()}
    unassigned = []
    for poly, w in polys:
        # use poly centroid y
        ys = [p[1] for p in poly]
        cy = sum(ys) / len(ys)
        hit = False
        for name, (ymin, ymax) in layers.items():
            if ymin <= cy <= ymax:
                assigned[name].append((poly, w))
                hit = True
                break
        if not hit:
            unassigned.append((poly, w))
    if unassigned:
        assigned["UNASSIGNED"] = unassigned
    return assigned

def load_json_file(path):
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, 'r', encoding='utf8') as f:
        return json.load(f)

def classify_layers_noninteractive(polys, bands):
    """bands: { name: [ymin, ymax], ... }"""
    layers = {k: (min(v), max(v)) for k, v in bands.items()}
    assigned = {k: [] for k in layers.keys()}
    unassigned = []
    for poly, w in polys:
        ys = [p[1] for p in poly]
        cy = sum(ys) / len(ys)
        hit = False
        for name, (ymin, ymax) in layers.items():
            if ymin <= cy <= ymax:
                assigned[name].append((poly, w))
                hit = True
                break
        if not hit:
            unassigned.append((poly, w))
    if unassigned:
        assigned['UNASSIGNED'] = unassigned
    return assigned

def main():
    parser = argparse.ArgumentParser(description="Convert Titanic plan PDF pages to DXF")
    parser.add_argument('--pdf', default=None, help='Path to local PDF (skip download)')
    parser.add_argument('--download', action='store_true', help='Force download of PDF')
    parser.add_argument('--calib-page', type=int, default=1, help='Page number for calibration (1-indexed)')
    parser.add_argument('--real-length', type=float, default=DEFAULT_REAL_LENGTH, help='Real-world length between calibration points')
    parser.add_argument('--units', choices=['m', 'ft'], default=UNITS)
    parser.add_argument('--dpi', type=int, default=200)
    parser.add_argument('--noninteractive', action='store_true', help='Run without GUI prompts')
    parser.add_argument('--all-pages', action='store_true', help='Process all pages in the PDF instead of TARGET_PAGES')
    parser.add_argument('--pages', default=None, help='Comma-separated 1-indexed page numbers to process (e.g. 1,3,5)')
    parser.add_argument('--bands-json', default=None, help='JSON file mapping layer names to [ymin,ymax] bands')
    parser.add_argument('--styles-json', default=None, help='JSON file mapping layer styles: {layer:{color:...,lineweight:...,closed:...}}')
    parser.add_argument('--close-polylines', action='store_true', help='Close polylines in DXF by default')
    parser.add_argument('--out', default='titanic_decks.dxf')
    parser.add_argument('--scale-factor', type=float, default=None, help='Direct scale factor: meters per PDF point (overrides calibration)')
    args = parser.parse_args()

    # Determine PDF path
    if args.pdf:
        pdf_path = args.pdf
    else:
        if args.download or not os.path.exists(LOCAL_PDF):
            pdf_path = download_pdf()
        else:
            pdf_path = LOCAL_PDF

    doc = fitz.open(pdf_path)

    # compute transform matrix: either from direct scale-factor or interactive calibration
    if args.scale_factor:
        a = args.scale_factor
        matrix = [[a, 0.0, 0.0], [0.0, a, 0.0]]
        print(f"Using provided scale-factor: {a} meters per PDF point")
    else:
        if args.noninteractive:
            # noninteractive fallback: derive from default real length and assume full-length on calib page width
            calib_idx = max(0, min(len(doc)-1, args.calib_page-1))
            page = doc[calib_idx]
            # approximate page width in points
            rect = page.mediabox
            page_width_pts = rect.x1 - rect.x0
            pt_to_m = 0.0254 / 72.0
            page_width_m = page_width_pts * pt_to_m
            a = args.real_length / page_width_m * pt_to_m
            # Note: this is a rough fallback; better to provide --scale-factor
            matrix = [[a, 0.0, 0.0], [0.0, a, 0.0]]
            print("Non-interactive: derived approximate scale (use --scale-factor for precise control)")
        else:
            # interactive calibration using clicked points
            calib_idx = max(0, min(len(doc)-1, args.calib_page-1))
            page = doc[calib_idx]
            img = rasterize_page(page, dpi=args.dpi)
            print(f"Showing page {calib_idx+1} for selecting two points corresponding to a known real length.")
            p1, p2 = interactive_scale_reference(img)
            matrix = compute_scale_from_clicks(page, p1, p2, args.real_length, units=args.units, dpi=args.dpi)

    # load optional JSON inputs
    bands = load_json_file(args.bands_json) if args.bands_json else None
    styles = load_json_file(args.styles_json) if args.styles_json else {}

    # decide which pages to process
    if args.all_pages:
        page_indices = list(range(len(doc)))
    elif args.pages:
        page_indices = [max(0, min(len(doc)-1, int(p)-1)) for p in args.pages.split(',') if p.strip()]
    else:
        page_indices = TARGET_PAGES

    all_layers = {}
    for idx in page_indices:
        if idx >= len(doc):
            continue
        pg = doc[idx]
        print(f"Extracting vector lines from page {idx+1}...")
        polys = page_drawings_to_polylines(pg)
        if not polys:
            try:
                print("No vector drawing objects found; running raster-to-polylines fallback...")
                polys = raster_to_polylines(pg, dpi=args.dpi)
            except Exception as e:
                print("Raster fallback failed:", e)
                polys = []
        polys_scaled = transform_polylines(polys, matrix)
        if args.noninteractive and bands:
            assigned = classify_layers_noninteractive(polys_scaled, bands)
        elif args.noninteractive and not bands:
            # assign all to a default layer
            assigned = {'PAGE_%d' % (idx+1): polys_scaled}
        else:
            print(f"Classify deck bands for page {idx+1}.")
            assigned = classify_layers(polys_scaled, page_number=idx)
        # Merge layers with styles
        for k, v in assigned.items():
            style = styles.get(k, {}) if isinstance(styles, dict) else {}
            entry = all_layers.setdefault(k, {'polys': [], 'style': style})
            entry['polys'].extend(v if isinstance(v, list) else v.get('polys', []))

    # Apply global close-polylines option if requested
    if args.close_polylines:
        for k, entry in all_layers.items():
            entry_style = entry.setdefault('style', {})
            entry_style['closed'] = True

    write_dxf(all_layers, out_path=args.out)
    print("Done. Import the DXF into your CAD and refine walls/fixtures as needed.")

if __name__ == "__main__":
    main()
