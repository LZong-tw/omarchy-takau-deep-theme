"""Shared scene description for the coral-jellyfish animated wallpaper.
Positions are in source pixels (2560x1600, origin top-left)."""
import numpy as np

W, H = 2560, 1600
FPS = 24
LOOP_S = 16.0
NFRAMES = int(FPS * LOOP_S)          # 384, frame i is at phase i/384
SEED = 20261220

# Jellyfish: bell centre x, y, bell radius, tail length in radii.
# Found as bright-cyan connected components of the picture, then checked by eye.
JELLY_RAW = [
    (2298, 408, 103, 3.3),
    (1830, 716,  64, 3.0),
    (1608, 1006, 61, 3.1),
    (1987, 829,  33, 2.8),
    (1723, 1109, 31, 2.8),
    (1324, 1190, 29, 2.8),
    (1918, 588,  25, 2.8),
    (2443, 260,  25, 3.0),
    (2165, 726,  22, 2.6),
    (1611, 855,  20, 2.6),
    (2021, 472,  19, 2.6),
    (2297, 272,  18, 2.8),
    (1808, 899,  17, 2.4),
    (1393, 1280, 18, 2.6),
    (2502, 310,  12, 2.4),
    (2070, 384,  12, 2.4),
    (1218, 1321, 10, 2.4),
    (2452, 343,  10, 2.2),
    (1792, 1001,  9, 2.2),
]
TAIL_DIR = (-0.64, 0.77)   # tentacles trail to the lower left in the painting

# Coral colonies: root x, y, tip x, y, half width, sway amplitude at tip (px)
CORAL_RAW = [
    (2450, 1005, 2290, 640, 260, 3.2),   # big orange sea fan, upper right
    (2440, 1000, 2140, 930, 150, 2.4),   # its long left arm
    (2480, 900, 2510, 560, 90, 2.4),    # right-edge branch
    (1962, 1262, 1905, 960, 170, 3.0),   # thin grey-orange fan, middle
    (2085, 1010, 2050, 890, 80, 1.8),    # teal fan behind
    (1708, 1528, 1690, 1215, 190, 3.0),  # orange fan, lower centre
    (2335, 1335, 2110, 1120, 170, 2.6),  # pink soft coral tree, left
    (2345, 1330, 2330, 1070, 120, 2.4),  # pink soft coral tree, right
    (2470, 1600, 2330, 1300, 220, 2.6),  # spiky pink soft coral, corner
    (1480, 1440, 1460, 1310, 110, 2.0),  # teal bush
    (1235, 1505, 1215, 1375, 90, 2.0),   # small fan, lower left
    (955, 1595, 950, 1465, 80, 1.8),     # far-left little fan
    (1330, 1560, 1330, 1470, 70, 1.4),   # low pale coral
    (1130, 1590, 1120, 1500, 70, 1.4),
]


def jellies():
    """Rows: cx, cy, R, L, pulses per loop, pulse phase, bob phase, glow phase,
    bob amp px, contraction, sway amp px."""
    rng = np.random.default_rng(SEED)
    out = []
    for i, (cx, cy, R, lr) in enumerate(JELLY_RAW):
        if R > 80:
            npulse = 3
        elif R > 40:
            npulse = 3 + (i % 2)
        else:
            npulse = int(rng.integers(4, 7))
        out.append(dict(
            cx=cx, cy=cy, R=R, L=lr * R, npulse=npulse,
            ph_pulse=float(rng.random()), ph_bob=float(rng.random()),
            ph_glow=float(rng.random()),
            bob=float(np.clip(0.065 * R, 1.0, 6.5)),
            contract=0.085 if R > 15 else 0.06,
            sway=float(np.clip(0.06 * R, 0.6, 6.0)),
        ))
    return out


def corals():
    rng = np.random.default_rng(SEED + 1)
    out = []
    for (rx, ry, tx, ty, hw, amp) in CORAL_RAW:
        out.append(dict(rx=rx, ry=ry, tx=tx, ty=ty, hw=hw, amp=amp,
                        ph=float(rng.random())))
    return out
