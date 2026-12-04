"""E94: locate ANOTHER instance of the object the frozen VLA grasped (pick retargeting without task knowledge).
Grasp point A (eef when the gripper first holds) from a frozen run's npz -> pixel (camera model) -> SigLIP patch feature of the
grasped object -> best-matching patch outside a radius around A -> B (backprojected at A's height). Writes a marked image."""
import sys
sys.path[:0] = [".", "library"]
import numpy as np
from PIL import Image, ImageDraw
from steerlib import analysis, scene
from steer.lab import Lab

pol, lab, _ = analysis.load()
out = sys.argv[1]
ims = []
for f in sys.argv[2:]:
    ep = Lab.load(f)
    d = ep.data
    g = d["robot0_gripper_qpos"][:, 0]
    held = np.nonzero((g > 0.0005) & (g < 0.03))[0]
    if not len(held):
        print(f, "no grasp"); continue
    A = d["robot0_eef_pos"][held[0]]
    img = d["agentview_image"][0]
    F = scene.patch_features(pol.policy, img)
    pa = scene.project(A - np.array([0, 0, 0.0]))
    r0, c0 = int(pa[1]) // 8, int(pa[0]) // 8
    reg = scene.region(F, pa, tau=0.5, radius=3)
    proto = F[reg].mean(0); proto /= np.linalg.norm(proto)
    s = F @ proto
    rr, cc = np.mgrid[:32, :32]
    s_ex = np.where((np.abs(rr - r0) <= 4) & (np.abs(cc - c0) <= 4), -1, s)
    s_ex[:8] = -1                                     # top rows: background / robot
    order = np.argsort(-s_ex.ravel())[:3]
    Bs = []
    for o in order:
        r, c = divmod(int(o), 32)
        pb = np.array([c * 8 + 4.0, r * 8 + 4.0])
        Bs.append((pb, float(s_ex[r, c]), scene.backproject(pb, A[2])))
    print(f, "A", A.round(3), "px", pa.round(0), "| B candidates:", [(b[0].tolist(), round(b[1], 2), b[2].round(3).tolist()) for b in Bs])
    im = Image.fromarray(np.ascontiguousarray(img[::-1, ::-1])).resize((512, 512))
    dr = ImageDraw.Draw(im)
    def mark(px, col):
        u, v = (255 - px[0]) * 2, (255 - px[1]) * 2
        dr.ellipse([u - 8, v - 8, u + 8, v + 8], outline=col, width=3)
    mark(pa, "red")
    for b, colr in zip(Bs, ["lime", "cyan", "yellow"]):
        mark(b[0], colr)
    ims.append(np.array(im))
Image.fromarray(np.concatenate(ims, 1)).save(out)
