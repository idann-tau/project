#!/usr/bin/env python3
"""
new_room.py - build the room model (room.json) for a NEW room, wall by wall,
from tape-measure numbers. Step by step guide: NEW_ROOM.md (repo root).

    python code/new_room.py --name my_room              # start, or carry on
    python code/new_room.py --name my_room --open       # also open each picture
    python code/new_room.py --name my_room --check      # only check + draw

It asks for the room, then goes around the 4 walls. On each wall: the flat
things on it (windows, doors, pictures, a TV) and the furniture standing
against it, then the furniture standing free in the room. After EVERY object:
  - it draws the room as it is now (plan + that wall seen from inside) into
    models/<name>/steps/, and the whole room into models/<name>/room_overview.png
  - it checks it (fits the wall? overlaps something? a door that does not
    reach the floor?) and prints the distances to its neighbours, to compare
    with the tape measure
  - you keep it, measure it again, or drop it.
Everything is saved to models/<name>/room.json after every object, so it can
be stopped and continued at any time.

The frame (the same one the localizer uses):
  origin  a floor corner of the room, picked by you
  wall y0 one of the two walls at that corner; x runs along it, length L
  wall x0 the other wall at that corner; y runs along it, width W
  wall yW faces y0, wall xL faces x0; z is up, H is the ceiling height
  Along a wall, a distance is always measured from the corner where that
  wall meets x0 (walls y0, yW) or y0 (walls x0, xL).
"""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

WALLS = ["y0", "xL", "yW", "x0"]                    # the order we walk around
FLAT_KINDS = {"1": "window", "2": "door", "3": "picture", "4": "tv", "5": "other"}
OTHER_WALL_AT_START = {"y0": "x0", "yW": "x0", "x0": "y0", "xL": "y0"}
OTHER_WALL_AT_END = {"y0": "xL", "yW": "xL", "x0": "yW", "xL": "yW"}
OPPOSITE = {"y0": "yW", "yW": "y0", "x0": "xL", "xL": "x0"}


# ---------------------------------------------------------------- input
def ask(prompt, default=None):
    d = f" [{default}]" if default is not None else ""
    while True:
        try:
            s = input(f"{prompt}{d}: ").strip()
        except EOFError:
            sys.exit("\n(input ended - everything so far is saved)")
        if s:
            return s
        if default is not None:
            return str(default)


def ask_m(prompt, lo=0.0, hi=20.0, default=None):
    """A length in metres. '115cm' or '115' (more than 20 -> cm) also work."""
    while True:
        s = ask(prompt + " (m)", default).lower().replace(",", ".")
        cm = s.endswith("cm")
        try:
            v = float(s[:-2] if cm else s)
        except ValueError:
            print("   a number please, e.g. 1.15 (metres) or 115cm")
            continue
        if cm or v > hi:
            v /= 100.0
            print(f"   read as {v:.3f} m")
        if lo - 1e-9 <= v <= hi + 1e-9:
            return round(v, 4)
        print(f"   must be between {lo:.2f} and {hi:.2f} m")


def ask_choice(prompt, choices):
    keys = "/".join(choices)
    while True:
        s = ask(f"{prompt} [{keys}]").lower()
        if s in choices:
            return s
        print(f"   one of: {keys}")


# ---------------------------------------------------------------- geometry
def wall_span(M, wall):
    L, W, H = M["room_m"]
    return W if wall in ("x0", "xL") else L


def wall_axes(M, wall):
    import from_room_json as F
    L, W, H = M["room_m"]
    return F.axes(wall, L, W)


def rect_corners(M, o):
    if o.get("corners_m") is not None:
        return np.asarray(o["corners_m"], float)
    org, ua, up, nrm = wall_axes(M, o["on"])
    p = org + ua * o["u_m"] + up * o["z_m"]
    return np.array([p, p + ua * o["w_m"], p + ua * o["w_m"] + up * o["h_m"], p + up * o["h_m"]])


def box_from_wall(M, wall, u, w, d, h, zb):
    """Furniture against a wall -> min corner + size along x, y, z."""
    L, W, H = M["room_m"]
    if wall == "y0":
        return [u, 0.0, zb], [w, d, h]
    if wall == "yW":
        return [u, W - d, zb], [w, d, h]
    if wall == "x0":
        return [0.0, u, zb], [d, w, h]
    return [L - d, u, zb], [d, w, h]                     # xL


def box_on_wall(M, o):
    """The part of a box's footprint along each wall it touches: {wall: (u0, u1)}."""
    L, W, H = M["room_m"]
    (x, y, z), (sx, sy, sz) = o["at_m"], o["size_m"]
    out, e = {}, 0.02
    if y <= e:              out["y0"] = (x, x + sx)
    if y + sy >= W - e:     out["yW"] = (x, x + sx)
    if x <= e:              out["x0"] = (y, y + sy)
    if x + sx >= L - e:     out["xL"] = (y, y + sy)
    return out


def overlap_1d(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


# ---------------------------------------------------------------- checks
def check_rect(M, o):
    """Problems (must fix) and notes (look again) for a flat object on a wall."""
    probs, notes = [], []
    L, W, H = M["room_m"]
    span = wall_span(M, o["on"])
    u, z, w, h = o["u_m"], o["z_m"], o["w_m"], o["h_m"]
    if u < -1e-6 or u + w > span + 1e-6:
        probs.append(f"it does not fit the wall: {u:.2f} + {w:.2f} = {u + w:.2f} m, the wall is {span:.2f} m")
    if z < -1e-6 or z + h > H + 1e-6:
        probs.append(f"it does not fit the height: {z:.2f} + {h:.2f} = {z + h:.2f} m, the ceiling is {H:.2f} m")
    if o.get("_kind") == "door" and z > 0.02:
        notes.append(f"a door that starts {z:.2f} m above the floor - right?")
    if o.get("_kind") == "window" and z < 0.3:
        notes.append(f"a window that starts {z:.2f} m above the floor - right?")
    for p in M["objects"]:
        if p is o or p.get("kind") != "rect" or p.get("on") != o["on"] or p.get("_part_of"):
            continue
        ou = overlap_1d(u, u + w, p["u_m"], p["u_m"] + p["w_m"])
        oz = overlap_1d(z, z + h, p["z_m"], p["z_m"] + p["h_m"])
        if ou > 0.01 and oz > 0.01:
            probs.append(f"it overlaps '{p['name']}' on the same wall ({ou:.2f} x {oz:.2f} m)")
    for p in M["objects"]:
        if p.get("kind") != "box":
            continue
        span_b = box_on_wall(M, p).get(o["on"])
        if span_b is None:
            continue
        top = p["at_m"][2] + p["size_m"][2]
        ou = overlap_1d(u, u + w, *span_b)
        if ou > 0.05 and z < top - 0.05:
            notes.append(f"'{p['name']}' stands in front of it (hides {ou:.2f} m of its width, up to {top:.2f} m)")
    return probs, notes


def check_box(M, o):
    probs, notes = [], []
    L, W, H = M["room_m"]
    a, s = np.array(o["at_m"]), np.array(o["size_m"])
    hi = a + s
    if (a < -1e-6).any() or hi[0] > L + 1e-6 or hi[1] > W + 1e-6 or hi[2] > H + 1e-6:
        probs.append(f"it does not fit in the room: x {a[0]:.2f}-{hi[0]:.2f} (room {L:.2f}), "
                     f"y {a[1]:.2f}-{hi[1]:.2f} (room {W:.2f}), z up to {hi[2]:.2f} (ceiling {H:.2f})")
    for p in M["objects"]:
        if p is o or p.get("kind") != "box":
            continue
        b, t = np.array(p["at_m"]), np.array(p["at_m"]) + np.array(p["size_m"])
        ov = np.minimum(hi, t) - np.maximum(a, b)
        if (ov > 0.02).all():
            notes.append(f"it overlaps '{p['name']}' ({ov[0]:.2f} x {ov[1]:.2f} x {ov[2]:.2f} m) - "
                         "fine only if one really sits on/in the other")
    return probs, notes


def neighbours(M, o):
    """Distances to compare with the tape measure."""
    lines = []
    L, W, H = M["room_m"]
    if o.get("kind") == "rect" and o.get("on"):
        wall, u, w = o["on"], o["u_m"], o["w_m"]
        span = wall_span(M, wall)
        left = [(u - (p["u_m"] + p["w_m"]), p["name"]) for p in M["objects"]
                if p is not o and p.get("kind") == "rect" and p.get("on") == wall and not p.get("_part_of")
                and p["u_m"] + p["w_m"] <= u + 1e-6]
        right = [(p["u_m"] - (u + w), p["name"]) for p in M["objects"]
                 if p is not o and p.get("kind") == "rect" and p.get("on") == wall and not p.get("_part_of")
                 and p["u_m"] >= u + w - 1e-6]
        a = min(left) if left else (u, f"the corner with wall {OTHER_WALL_AT_START[wall]}")
        b = min(right) if right else (span - u - w, f"the corner with wall {OTHER_WALL_AT_END[wall]}")
        lines.append(f"from {a[1]} to it: {a[0]:.2f} m")
        lines.append(f"from it to {b[1]}: {b[0]:.2f} m")
        lines.append(f"floor to its bottom edge: {o['z_m']:.2f} m, its top edge to the ceiling: {H - o['z_m'] - o['h_m']:.2f} m")
    elif o.get("kind") == "box":
        (x, y, z), (sx, sy, sz) = o["at_m"], o["size_m"]
        lines.append(f"free space to wall x0: {x:.2f} m, to wall xL: {L - x - sx:.2f} m")
        lines.append(f"free space to wall y0: {y:.2f} m, to wall yW: {W - y - sy:.2f} m")
        for p in M["objects"]:
            if p is o or p.get("kind") != "box":
                continue
            (px, py, _), (psx, psy, _) = p["at_m"], p["size_m"]
            gx = max(px - (x + sx), x - (px + psx))
            gy = max(py - (y + sy), y - (py + psy))
            if gx > 0 and gy <= 0:
                lines.append(f"gap to '{p['name']}' (along x): {gx:.2f} m")
            elif gy > 0 and gx <= 0:
                lines.append(f"gap to '{p['name']}' (along y): {gy:.2f} m")
    return lines


def check_all(M):
    out = []
    names = [o["name"] for o in M["objects"]]
    for n in sorted({n for n in names if names.count(n) > 1}):
        out.append(("problem", f"two objects are called '{n}' - names must be different"))
    for o in M["objects"]:
        if o.get("_part_of"):
            continue
        if o["kind"] == "box":
            p, n = check_box(M, o)
        elif o.get("on"):
            p, n = check_rect(M, o)
        else:
            p, n = [], []
        out += [("problem", f"{o['name']}: {x}") for x in p] + [("note", f"{o['name']}: {x}") for x in n]
    if not any(o["name"].startswith("window") for o in M["objects"]):
        out.append(("note", "no window - the drone gets its position from windows today"))
    if M.get("_home") and M["_home"] not in names:
        out.append(("problem", f"the start window '{M['_home']}' is not in the model"))
    return out


# ---------------------------------------------------------------- drawing
def draw(M, folder, step, newest=None, wall=None, open_it=False):
    """Plan + the wall of the newest object (seen from inside) for this step,
    and the whole room into room_overview.png."""
    import cv2
    os.makedirs(os.path.join(folder, "steps"), exist_ok=True)
    plan = draw_plan(M, newest)
    tiles = [plan]
    if wall:
        tiles.append(draw_wall(M, wall, newest))
    img = stack(tiles)
    name = f"{step:02d}_" + "".join(c if c.isalnum() else "_" for c in (newest or wall or "room"))[:40] + ".png"
    path = os.path.join(folder, "steps", name)
    cv2.imwrite(path, img)
    over = stack([plan] + [draw_wall(M, w_, newest) for w_ in WALLS])
    cv2.imwrite(os.path.join(folder, "room_overview.png"), over)
    print(f"   picture: {os.path.relpath(path, ROOT)}   (whole room: {os.path.relpath(os.path.join(folder, 'room_overview.png'), ROOT)})")
    if open_it:
        try:
            if sys.platform.startswith("win"):
                os.startfile(path)
            else:
                subprocess.Popen(["xdg-open" if sys.platform.startswith("linux") else "open", path])
        except Exception:
            pass
    return path


def stack(tiles):
    import cv2
    wmax = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 10, 0, wmax - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    return np.vstack(tiles)


COL = {"window": (200, 140, 40), "door": (40, 110, 200), "picture": (160, 60, 160), "tv": (60, 60, 60),
       "other": (0, 150, 150), "box": (120, 150, 190)}


def kind_of(o):
    if o.get("kind") == "box":
        return "box"
    n = o.get("_kind") or o["name"].split()[0]
    return n if n in COL else "other"


def draw_plan(M, newest):
    import cv2
    L, W, H = M["room_m"]
    s = 640.0 / max(L, W)
    m = 70
    img = np.full((int(W * s) + 2 * m, int(L * s) + 2 * m, 3), 255, np.uint8)
    P = lambda x, y: (int(m + x * s), int(m + (W - y) * s))      # y up on the page
    cv2.rectangle(img, P(0, W), P(L, 0), (0, 0, 0), 2)
    cv2.putText(img, "PLAN (from above)", (10, 22), 0, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.circle(img, P(0, 0), 6, (0, 0, 255), -1)
    cv2.putText(img, "origin", (P(0, 0)[0] - 60, P(0, 0)[1] + 22), 0, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    for wl, (x, y) in {"y0": (L / 2, 0), "yW": (L / 2, W), "x0": (0, W / 2), "xL": (L, W / 2)}.items():
        p = P(x, y)
        off = {"y0": (-20, 45), "yW": (-20, -30), "x0": (-66, -8), "xL": (14, 5)}[wl]
        cv2.putText(img, f"wall {wl}", (p[0] + off[0], p[1] + off[1]), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"L = {L:.2f} m (x)", (P(L / 2, 0)[0] - 60, P(0, 0)[1] + 62), 0, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(img, f"W = {W:.2f} m", (4, P(0, W / 2)[1] + 24), 0, 0.42, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(img, "(y)", (4, P(0, W / 2)[1] + 42), 0, 0.42, (90, 90, 90), 1, cv2.LINE_AA)
    labels = []
    order = sorted([o for o in M["objects"] if not o.get("_part_of")],
                   key=lambda o: (o["kind"] != "box", -(o["size_m"][0] * o["size_m"][1]) if o["kind"] == "box" else 0))
    for o in order:                                   # big boxes first, then smaller, then the walls' things
        hot = o["name"] == newest
        if o["kind"] == "box":
            (x, y, z), (sx, sy, sz) = o["at_m"], o["size_m"]
            c = (0, 0, 230) if hot else COL["box"]
            cv2.rectangle(img, P(x, y + sy), P(x + sx, y), c, -1)
            cv2.rectangle(img, P(x, y + sy), P(x + sx, y), (60, 60, 60), 1)
            cx, cy = P(x + sx / 2, y + sy / 2)
            txt = o["name"][:22]
            tw = cv2.getTextSize(txt, 0, 0.42, 1)[0][0]
            if sx * s < tw + 6:                       # too thin for the name: write it beside
                labels.append((txt, (P(x + sx, 0)[0] + 4, cy), (0, 0, 0)))
            else:
                labels.append((txt, (cx - tw // 2, cy + 5), (0, 0, 0)))
        elif o.get("on"):
            C = rect_corners(M, o)
            a, b = P(*C[0][:2]), P(*C[1][:2])
            c = (0, 0, 230) if hot else COL[kind_of(o)]
            cv2.line(img, a, b, c, 7 if hot else 5)
            mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
            txt = o["name"][:18]
            tw = cv2.getTextSize(txt, 0, 0.42, 1)[0][0]
            org_t = {"y0": (mid[0] - tw // 2, mid[1] - 10), "yW": (mid[0] - tw // 2, mid[1] + 20),
                     "x0": (mid[0] + 10, mid[1] + 5), "xL": (mid[0] - 10 - tw, mid[1] + 5)}[o["on"]]
            labels.append((txt, org_t, c))
    for txt, org_t, c in labels:                      # names on top of everything
        tw, th = cv2.getTextSize(txt, 0, 0.42, 1)[0]
        cv2.rectangle(img, (org_t[0] - 2, org_t[1] - th - 3), (org_t[0] + tw + 2, org_t[1] + 4), (255, 255, 255), -1)
        cv2.putText(img, txt, org_t, 0, 0.42, c, 1, cv2.LINE_AA)
    return img


def draw_wall(M, wall, newest):
    """The wall as you see it standing in the room, facing it."""
    import cv2
    L, W, H = M["room_m"]
    span = wall_span(M, wall)
    org, ua, up, nrm = wall_axes(M, wall)
    # looking at the wall from inside: forward = -normal, right = forward x up
    right = np.cross(-nrm, [0, 0, 1.0])
    flip = float(np.dot(right, ua)) < 0                   # u grows to the LEFT on the page
    s = 640.0 / max(span, H)
    m = 60
    img = np.full((int(H * s) + 2 * m, int(span * s) + 2 * m, 3), 255, np.uint8)
    U = lambda u: int(m + ((span - u) if flip else u) * s)
    Z = lambda z: int(m + (H - z) * s)
    cv2.rectangle(img, (U(0), Z(H)), (U(span), Z(0)), (0, 0, 0), 2)
    cv2.putText(img, f"WALL {wall} - as you see it standing in the room, facing it", (10, 20), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    lo, hi = OTHER_WALL_AT_START[wall], OTHER_WALL_AT_END[wall]
    cv2.putText(img, f"corner {lo} (0.00)", (U(0) - (90 if flip else 0), Z(0) + 22), 0, 0.42, (0, 0, 200), 1, cv2.LINE_AA)
    cv2.putText(img, f"corner {hi} ({span:.2f})", (U(span) - (0 if flip else 110), Z(0) + 22), 0, 0.42, (90, 90, 90), 1, cv2.LINE_AA)
    for o in M["objects"]:
        if o["kind"] == "box":
            sp = box_on_wall(M, o).get(wall)
            if sp is None:
                continue
            z0, z1 = o["at_m"][2], o["at_m"][2] + o["size_m"][2]
            c = (0, 0, 230) if o["name"] == newest else COL["box"]
            cv2.rectangle(img, (U(sp[0]), Z(z1)), (U(sp[1]), Z(z0)), c, 2)
            cv2.putText(img, o["name"][:20], (min(U(sp[0]), U(sp[1])) + 4, Z(z1) + 16), 0, 0.42, c, 1, cv2.LINE_AA)
        elif o.get("on") == wall:
            u, z, w, h = o["u_m"], o["z_m"], o["w_m"], o["h_m"]
            hot = o["name"] == newest
            c = (0, 0, 230) if hot else COL[kind_of(o)]
            cv2.rectangle(img, (U(u), Z(z + h)), (U(u + w), Z(z)), c, 3 if hot else 2)
            if o.get("_part_of"):
                continue
            x_txt = min(U(u), U(u + w)) + 4
            cv2.putText(img, o["name"][:20], (x_txt, Z(z + h) + 16), 0, 0.42, c, 1, cv2.LINE_AA)
            cv2.putText(img, f"{w:.2f} x {h:.2f}", (x_txt, Z(z + h) + 32), 0, 0.38, c, 1, cv2.LINE_AA)
            cv2.putText(img, f"u {u:.2f}  z {z:.2f}", (x_txt, Z(z) - 6), 0, 0.38, c, 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- the model file
def blank(name):
    return {"_from": "new_room.py", "_name": name,
            "_frame": "origin = the floor corner where walls y0 and x0 meet; x along y0 (L), y along x0 (W), z up",
            "room_m": None, "objects": []}


def save(M, folder):
    os.makedirs(folder, exist_ok=True)
    M["_saved"] = time.strftime("%Y-%m-%d %H:%M")
    path = os.path.join(folder, "room.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(M, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return path


def localizer_reads_it(M):
    """Run the model through the localizer's own loader, as a flight would."""
    import from_room_json as F, detect_rects as D
    dm, skipped = F.convert(M, False, set())
    cat = D.catalogue(dm)
    return len(cat), skipped


# ---------------------------------------------------------------- the questions
WALL_HELP = {
    "y0": "the wall where the origin is, the one x runs along (length L)",
    "x0": "the other wall at the origin corner (y runs along it, width W)",
    "yW": "the wall FACING wall y0",
    "xL": "the wall FACING wall x0",
}


def show_result(M, o, folder, step, wall, open_it):
    if o["kind"] == "box":
        p, n = check_box(M, o)
    else:
        p, n = check_rect(M, o)
    draw(M, folder, step, o["name"], wall, open_it)
    for x in neighbours(M, o):
        print(f"   measure to confirm -> {x}")
    for x in p:
        print(f"   PROBLEM: {x}")
    for x in n:
        print(f"   look again: {x}")
    return p


def ask_flat(M, wall, used):
    span = wall_span(M, wall)
    L, W, H = M["room_m"]
    print("   what is it?  1 window   2 door   3 picture   4 tv   5 other flat rectangle")
    kind = FLAT_KINDS[ask_choice("   kind", list(FLAT_KINDS))]
    k = 2
    base = kind if kind != "other" else "panel"
    name = base
    while name in used:
        name = f"{base} {k}"; k += 1
    name = ask("   name (must be different from the others; it starts with the kind)", name)
    if kind != "other" and not name.startswith(kind):
        name = f"{kind} {name}"
        print(f"   named '{name}' (the localizer finds objects by the first word)")
    print(f"   measure along the wall FROM THE CORNER WITH WALL {OTHER_WALL_AT_START[wall]}.")
    if kind in ("window", "door"):
        print("   measure the OUTER edge of the frame (what a camera sees as the outline), not the glass.")
    u = ask_m("   distance from that corner to its NEAR edge", 0, span)
    w = ask_m("   its width", 0.05, span)
    z = 0.0 if kind == "door" else ask_m("   height of its BOTTOM edge above the floor", 0, H)
    h = ask_m("   its height", 0.05, H)
    return {"name": name, "kind": "rect", "on": wall, "u_m": u, "z_m": z, "w_m": w, "h_m": h, "_kind": kind}


def ask_box_wall(M, wall, used):
    span = wall_span(M, wall)
    L, W, H = M["room_m"]
    name = ask("   name of the furniture (bed, wardrobe, desk, ...)")
    while name in used:
        name = ask(f"   '{name}' is taken - another name")
    print(f"   measure along the wall FROM THE CORNER WITH WALL {OTHER_WALL_AT_START[wall]}.")
    u = ask_m("   distance from that corner to its NEAR side", 0, span)
    w = ask_m("   its width ALONG the wall", 0.05, span)
    d = ask_m("   its depth AWAY from the wall", 0.05, max(L, W))
    zb = ask_m("   height of its BOTTOM above the floor (0 if it stands on the floor)", 0, H, 0)
    top = ask_m("   height of its TOP above the floor", zb + 0.02, H)
    at, size = box_from_wall(M, wall, u, w, d, top - zb, zb)
    return {"name": name, "kind": "box", "at_m": [round(v, 4) for v in at],
            "size_m": [round(v, 4) for v in size], "yaw_deg": 0.0, "_against": wall}


def ask_box_free(M, used):
    L, W, H = M["room_m"]
    name = ask("   name of the furniture")
    while name in used:
        name = ask(f"   '{name}' is taken - another name")
    print("   it must stand square to the walls (turned furniture is not supported).")
    x = ask_m("   from wall x0 to its nearest side", 0, L)
    y = ask_m("   from wall y0 to its nearest side", 0, W)
    sx = ask_m("   its size along x (parallel to wall y0)", 0.05, L)
    sy = ask_m("   its size along y (parallel to wall x0)", 0.05, W)
    h = ask_m("   its height (top surface)", 0.02, H)
    return {"name": name, "kind": "box", "at_m": [x, y, 0.0], "size_m": [sx, sy, h], "yaw_deg": 0.0}


def object_loop(M, folder, state, wall, maker, open_it):
    """Ask one object, draw + check it, keep / measure again / drop."""
    while True:
        used = {o["name"] for o in M["objects"]}
        o = maker(M, wall, used) if wall else maker(M, used)
        M["objects"].append(o)
        state["step"] += 1
        print()
        probs = show_result(M, o, folder, state["step"], wall, open_it)
        choice = ask_choice("   keep it (k), measure it again (r), or drop it (d)?" +
                            ("  - there is a PROBLEM, keeping it is not allowed" if probs else ""),
                            ["r", "d"] if probs else ["k", "r", "d"])
        if choice == "k":
            save(M, folder)
            return o
        M["objects"].remove(o)
        if choice == "d":
            save(M, folder)
            draw(M, folder, state["step"], None, wall)
            return None
        print("   again:")


def edit_menu(M, folder, state, wall, open_it):
    mine = [o for o in M["objects"] if o.get("on") == wall or (o["kind"] == "box" and wall in box_on_wall(M, o))]
    if not mine:
        print("   nothing on this wall yet")
        return
    for i, o in enumerate(mine, 1):
        print(f"   {i}. {o['name']}")
    s = ask("   which one to drop (the number; measure it again by adding it anew), or Enter to go back", "")
    if s.isdigit() and 1 <= int(s) <= len(mine):
        M["objects"].remove(mine[int(s) - 1])
        save(M, folder)
        state["step"] += 1
        draw(M, folder, state["step"], None, wall, open_it)
        print(f"   dropped '{mine[int(s) - 1]['name']}'")


def walk(M, folder, open_it):
    state = {"step": len([f for f in os.listdir(os.path.join(folder, "steps"))]) if os.path.isdir(os.path.join(folder, "steps")) else 0}
    L, W, H = M["room_m"]
    done = M.setdefault("_walls_done", [])
    for wall in WALLS:
        if wall in done:
            continue
        print("\n" + "=" * 72)
        print(f" WALL {wall}: {WALL_HELP[wall]}  -  {wall_span(M, wall):.2f} m long")
        print(f" Distances along it are measured from its corner with wall {OTHER_WALL_AT_START[wall]}.")
        print("=" * 72)
        state["step"] += 1
        draw(M, folder, state["step"], None, wall, open_it)
        while True:
            c = ask_choice("\n on this wall: add a flat thing (f) - window/door/picture/tv, furniture against it (b), "
                           "drop something (x), wall done (n)", ["f", "b", "x", "n"])
            if c == "f":
                object_loop(M, folder, state, wall, ask_flat, open_it)
            elif c == "b":
                object_loop(M, folder, state, wall, ask_box_wall, open_it)
            elif c == "x":
                edit_menu(M, folder, state, wall, open_it)
            else:
                done.append(wall)
                save(M, folder)
                break
    if "free" not in done:
        print("\n" + "=" * 72)
        print(" FURNITURE STANDING FREE (not against any wall)")
        print("=" * 72)
        while ask_choice(" add one (a) or done (n)", ["a", "n"]) == "a":
            object_loop(M, folder, state, None, ask_box_free, open_it)
        done.append("free")
        save(M, folder)
    if not M.get("_home"):
        wins = [o["name"] for o in M["objects"] if o["name"].startswith("window") and not o.get("_part_of")]
        if wins:
            print("\n Which window will the drone FACE when it takes off? (the mission starts facing it)")
            for i, n in enumerate(wins, 1):
                print(f"   {i}. {n}")
            s = ask("   number", 1)
            M["_home"] = wins[int(s) - 1] if s.isdigit() and 1 <= int(s) <= len(wins) else wins[0]
            save(M, folder)


def final_check(M, folder, open_it):
    print("\n" + "=" * 72)
    print(" CHECK OF THE WHOLE ROOM")
    print("=" * 72)
    issues = check_all(M)
    for kind, msg in issues:
        print(f"   {'PROBLEM' if kind == 'problem' else 'look again'}: {msg}")
    if not issues:
        print("   no problems found")
    n, skipped = localizer_reads_it(M)
    for nm, why in skipped:
        print(f"   PROBLEM: the localizer skips '{nm}': {why}")
    print(f"   the localizer reads the model: {n} rectangles to match against")
    path = os.path.join(folder, "room_overview.png")
    stepn = len(os.listdir(os.path.join(folder, "steps"))) + 1 if os.path.isdir(os.path.join(folder, "steps")) else 1
    draw(M, folder, stepn, None, None, False)
    if open_it:
        try:
            os.startfile(path) if sys.platform.startswith("win") else None
        except Exception:
            pass
    bad = [m for k, m in issues if k == "problem"] + [s for s in skipped]
    print(f"\n   model: {os.path.relpath(os.path.join(folder, 'room.json'), ROOT)}")
    print(f"   whole room picture: {os.path.relpath(path, ROOT)}")
    print("   next: NEW_ROOM.md, step 4 (check it with the drone in your hand, before any flight)")
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="the room's name: the model goes to models/<name>/")
    ap.add_argument("--open", action="store_true", help="open each picture as it is drawn")
    ap.add_argument("--check", action="store_true", help="only check and draw an existing model")
    a = ap.parse_args()
    folder = os.path.join(ROOT, "models", a.name)
    path = os.path.join(folder, "room.json")
    if os.path.exists(path):
        M = json.load(open(path, encoding="utf-8"))
        print(f"carrying on with {os.path.relpath(path, ROOT)}: {len(M['objects'])} objects, "
              f"walls done: {', '.join(M.get('_walls_done', [])) or 'none'}")
    else:
        if a.check:
            sys.exit(f"{path} does not exist")
        M = blank(a.name)
    if a.check:
        sys.exit(0 if final_check(M, folder, a.open) else 1)
    if not M.get("room_m"):
        print("THE ROOM.  Pick a floor corner = the ORIGIN. Of the two walls meeting there:")
        print("  wall y0 = the one you will call 'length'  (x runs along it)")
        print("  wall x0 = the other one, 'width'           (y runs along it)")
        print("Write down which is which (a photo with a note helps). Every distance along a wall")
        print("is measured from the end nearer to that origin corner's walls - the program says which.\n")
        L = ask_m("length of wall y0, corner to corner", 1, 20)
        W = ask_m("length of wall x0, corner to corner", 1, 20)
        H = ask_m("ceiling height", 1.8, 6)
        M["room_m"] = [L, W, H]
        save(M, folder)
        draw(M, folder, 0, None, None, a.open)
    walk(M, folder, a.open)
    ok = final_check(M, folder, a.open)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
