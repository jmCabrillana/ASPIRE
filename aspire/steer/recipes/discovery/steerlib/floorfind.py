"""Find a known object on the floor from the agentview frame: every known object competes for every place.
Like objid.locate_competitive, with the calibrated floor camera (floorcam) setting the template scale at each place, so no scale search.
locate(img_view, T, name) -> dict(u, v (bottom), xy (floor point under the bottom edge), score, margin)"""
import cv2, numpy as np
from scipy.optimize import linear_sum_assignment
from . import floorcam as fc


def _depth(u, v):
    g = fc.ground(u, v); return float((np.r_[g, 0] - fc.POS) @ fc.R[:, 2])


def _mask(p):
    q = p.astype(np.float32); b = np.concatenate([q[0], q[-1], q[:, 0], q[:, -1]])
    m = (np.linalg.norm(q - np.median(b, 0), axis=2) > 40).astype(np.uint8)
    return m if m.sum() > 30 else np.ones_like(m)


def _hist(p, m):
    lab = cv2.cvtColor(p.astype(np.uint8), cv2.COLOR_RGB2LAB)
    h = cv2.calcHist([lab], [0, 1, 2], m, [6, 16, 16], [0, 256, 90, 190, 90, 190]); h = cv2.GaussianBlur(h.reshape(6, -1), (0, 0), .8).ravel()
    return h / max(h.sum(), 1e-6)


def score_maps(img, T, names, wh=0.6):
    """per object: list of (u, v_bottom, score, ncc, hist) NMS peaks; and a scorer at any place."""
    im = img.astype(np.float32); rows = {}
    for n in names:
        t = T[n]; z0 = _depth(t["u"], t["v"])
        rows[n] = {}
        for vb in range(110, 236, 4):
            s = round(z0 / _depth(128, vb), 2)
            p = cv2.resize(t["patch"].astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            cx, bo = t["cx"] * s, t["bottom"] * s
            y0 = int(max(0, vb - 5 - bo)); y1 = int(min(256, vb + 5 - bo + p.shape[0] + 1))
            r = cv2.matchTemplate(im[y0:y1], p.astype(np.float32), cv2.TM_CCOEFF_NORMED)
            rows[n][vb] = (r, y0, p, _mask(p), cx, bo)
    return rows


def at(rows, img, n, u, v, rad=5, wh=0.6):
    """best match of object n near a place; repeated from the found place (up to 3 times), so scale and place agree."""
    out = _at(rows, img, n, u, v, rad)
    for _ in range(4):
        new = _at(rows, img, n, out[2], out[3], rad)
        if abs(new[3] - v) > 14 or new[0] + wh * new[1] <= out[0] + wh * out[1] + 1e-4:
            break
        out = new
    return out


def _at(rows, img, n, u, v, rad):
    best = (-9, 0, 0, 0, 0)
    for vb, (r, y0, p, m, cx, bo) in rows[n].items():
        if abs(vb - v) > 4.1:
            continue
        x = int(round(u - cx)); y = int(round(v - bo)) - y0
        a, b, c, d = max(0, y - rad), y + rad + 1, max(0, x - rad), x + rad + 1
        w = r[a:b, c:d]
        if not w.size or b <= 0 or d <= 0:
            continue
        j, i = np.unravel_index(int(np.argmax(w)), w.shape); s = float(w[j, i])
        if s > best[0]:
            best = (s, i + c, j + a + y0, vb, n)
    if best[0] < -1:
        return -1, 0, u, v
    s, x, y, vb, _ = best; r, y0, p, m, cx, bo = rows[n][vb]
    q = img[y:y + p.shape[0], x:x + p.shape[1]]; mm = m[:q.shape[0], :q.shape[1]]
    h = float(np.minimum(_hist(p, m), _hist(q, mm)).sum())
    return s, h, x + cx, y + bo


def candidates(rows, k=5, vmin=108):
    c = []
    for n in rows:
        for vb, (r, y0, p, m, cx, bo) in rows[n].items():
            q = r.copy()
            for _ in range(k):
                y, x = np.unravel_index(int(np.argmax(q)), q.shape); s = float(q[y, x])
                if s < .5: break
                c.append((s, x + cx, y + y0 + bo)); q[max(0, y - 5):y + 6, max(0, x - 8):x + 9] = -1
    c.sort(reverse=True); out = []
    for s, u, v in c:
        if v > vmin and 12 < u < 244 and all(abs(u - a) > 9 or abs(v - b) > 14 for a, b in out):
            out.append((u, v))
    return out[:14]


def locate_all(img, T, wh=0.6):
    names = [n for n in T if n[0] != "_"]; rows = score_maps(img, T, names); C = candidates(rows)
    A = [[at(rows, img, n, u, v) for u, v in C] for n in names]
    S = np.array([[a[0] + wh * a[1] for a in r] for r in A])
    ri, ci = linear_sum_assignment(-S)
    return {names[i]: dict(u=A[i][j][2], v=A[i][j][3], score=S[i, j], ncc=A[i][j][0], hist=A[i][j][1], xy=fc.ground(A[i][j][2], A[i][j][3])) for i, j in zip(ri, ci)}, S, C, names


# ---- several views per object, harvested from the ten trained scenes by the finder itself (tools/build_views.py) ----------------
def merge_rows(img, B, names):
    """B: name -> list of templates. Returns a list of row dicts, one per view index."""
    k = max(len(B[n]) for n in names); return [score_maps(img, {n: B[n][i] for n in names if i < len(B[n])}, [n for n in names if i < len(B[n])]) for i in range(k)]


def locate_bank(img, B, wh=0.6, T=None):
    """As locate_all, score = best view. T (templates with '__basket__'): places inside the basket's box are left out."""
    bk = basket(img, T)[2] if T is not None else (-999, 0)
    names = list(B); RR = merge_rows(img, B, names)
    C = []
    for rows in RR:
        for c in candidates(rows):
            if all(abs(c[0] - a) > 9 or abs(c[1] - b) > 14 for a, b in C) and not (abs(c[0] - bk[0]) < 36 and -70 < c[1] - bk[1] < 6):
                C.append(c)
    best = lambda n, u, v: max((at(rows, img, n, u, v) for rows in RR if n in rows), key=lambda a: a[0] + wh * a[1])
    fine = []                                       # move every candidate to where its best object sits, then merge: one candidate per object
    for u, v in C:
        b = max((best(n, u, v) for n in names), key=lambda a: a[0] + wh * a[1]); fine.append((b[0] + wh * b[1], b[2], b[3]))
    C = []
    for _, u, v in sorted(fine, reverse=True):
        if all(abs(u - a) > 9 or abs(v - b) > 14 for a, b in C):
            C.append((u, v))
    C += [(-99., 150.)] * max(0, len(names) - len(C))
    A = [[best(n, u, v) if u > 0 else (0, 0, u, v) for u, v in C] for n in names]
    S = np.array([[a[0] + wh * a[1] for a in r] for r in A]); ri, ci = linear_sum_assignment(-(np.maximum(S - .9, 0) + .01 * S))   # poor matches (absent objects) may not outbid
    return {names[i]: dict(u=A[i][j][2], v=A[i][j][3], score=S[i, j], ncc=A[i][j][0], hist=A[i][j][1], xy=fc.ground(A[i][j][2], A[i][j][3])) for i, j in zip(ri, ci)}, S, C, names


def crop(img, u, v, t):
    """template cut at a found place, box = the template's box at that depth (+2 px)."""
    s = _depth(t["u"], t["v"]) / _depth(u, v); h, w = t["patch"].shape[:2]
    x0, y0 = int(round(u - t["cx"] * s)), int(round(v - t["bottom"] * s)); p = img[max(0, y0):int(y0 + h * s) + 1, max(0, x0):int(x0 + w * s) + 1].copy()
    return dict(patch=p, cx=float(u - max(0, x0)), bottom=float(v - max(0, y0)), u=float(u), v=float(v))


BASKET0 = np.array([0.085, 0.263])                 # floor point of the basket template, mean over the ten trained scenes (spread < 1 cm)


def basket(img, T):
    """(shift of the basket from its trained place in m, score)."""
    t = T["__basket__"]; best = (-1, 0, 0); z0 = _depth(t["u"], t["v"]); im = img.astype(np.float32)
    for vb in range(120, 210, 6):
        s = z0 / _depth(t["u"], vb); p = cv2.resize(t["patch"].astype(np.uint8), None, fx=s, fy=s).astype(np.float32); bo = t["bottom"] * s
        y0 = int(max(0, vb - 5 - bo)); r = cv2.matchTemplate(im[y0:int(min(256, vb + 6 - bo + p.shape[0]))], p, cv2.TM_CCOEFF_NORMED)
        j, i = np.unravel_index(int(np.argmax(r)), r.shape)
        if r[j, i] > best[0]:
            best = (float(r[j, i]), i + t["cx"] * s, j + y0 + bo)
    return fc.ground(best[1], best[2]) - BASKET0, best[0], (best[1], best[2])
