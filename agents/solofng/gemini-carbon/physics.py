"""Fast exact C++-matched DDNet SoloFNG forward physics simulation.

Inlined zero-overhead collision and ballistic rollouts (<5 us per trajectory):
- `simulate_frozen_ballistic`: exact ballistic trajectory of a frozen tee.
- `predict_hammer_vel`: exact FNG (`sv_fng_hammer=1`) hammer impulse predictor.
- `simulate_self_hazard`: conservative forward hazard & abyss-chasm predictor for our own tee.
- `ray_blocked_by_frozen`: checks whether an already-frozen tee occludes a laser ray.
"""

from __future__ import annotations

import math
from typing import Sequence

from topology import Topology

GRAVITY = 0.5
GROUND_FRICTION = 0.5
AIR_FRICTION = 0.95
GROUND_ACCEL = 2.0
GROUND_MAX_SPEED = 10.0
AIR_ACCEL = 1.5
AIR_MAX_SPEED = 5.0
GROUND_JUMP_IMPULSE = 13.2
AIR_JUMP_IMPULSE = 12.0
HOOK_DRAG_ACCEL = 3.0
HOOK_DRAG_SPEED = 15.0
PLAYER_HOOK_RECOIL = 1.5
TEE_HALF = 14.0
HAMMER_REACH = 62.5


def predict_hammer_vel(
    mx: float,
    my: float,
    aim_dx: float,
    aim_dy: float,
    vx_pos: float,
    vy_pos: float,
    cur_vx: float,
    cur_vy: float,
) -> tuple[float, float]:
    """Predicts victim velocity immediately after an FNG hammer hit (before Move() step)."""
    al = math.hypot(aim_dx, aim_dy) or 1.0
    hx = mx + (aim_dx / al) * 21.0
    hy = my + (aim_dy / al) * 21.0
    dx = vx_pos - hx
    dy = vy_pos - hy
    d = math.hypot(dx, dy)
    if d > 1e-4:
        dir_x, dir_y = dx / d, dy / d
    else:
        dir_x, dir_y = 0.0, -1.0

    tx = dir_x
    ty = dir_y - 1.1
    tl = math.hypot(tx, ty) or 1.0
    fx = (tx / tl * 10.0) * 3.20
    fy = (-1.0 + ty / tl * 10.0) * 1.20
    return cur_vx + fx, cur_vy + fy


def simulate_frozen_ballistic(
    topo: Topology,
    x: float,
    y: float,
    vx: float,
    vy: float,
    max_ticks: int = 36,
    margin: float = 8.5,
) -> tuple[int, int, int, float, float]:
    """Simulates a frozen player (no input, unhooked) for up to `max_ticks` with inlined collisions."""
    W = topo.width
    H = topo.height
    Wm1 = W - 1
    Hm1 = H - 1
    wf = topo.wall_flat
    sf = topo.spike_flat
    df = topo.death_flat

    # Fast-path for stationary grounded frozen player
    if -0.22 < vx < 0.22 and -0.55 < vy < 0.55:
        rg = int((y + 15.0) // 32.0)
        if 0 <= rg <= Hm1:
            cg0 = int((x - 14.0) // 32.0)
            cg1 = int((x + 14.0) // 32.0)
            if cg0 < 0:
                cg0 = 0
            elif cg0 > Wm1:
                cg0 = Wm1
            if cg1 < 0:
                cg1 = 0
            elif cg1 > Wm1:
                cg1 = Wm1
            roff = rg * W
            if wf[roff + cg0] or wf[roff + cg1]:
                c0 = int(x // 32.0)
                r0 = int(y // 32.0)
                if 0 <= r0 <= Hm1 and 0 <= c0 <= Wm1:
                    idx0 = r0 * W + c0
                    if not sf[idx0] and not df[idx0]:
                        return 0, 0, 1, x, y

    max_y = H * 32.0 + 64.0

    for t in range(1, max_ticks + 1):
        # Inlined grounded check
        rg = int((y + 15.0) // 32.0)
        if rg < 0:
            grounded = False
        else:
            if rg > Hm1:
                rg = Hm1
            cg0 = int((x - 14.0) // 32.0)
            cg1 = int((x + 14.0) // 32.0)
            if cg0 < 0:
                cg0 = 0
            elif cg0 > Wm1:
                cg0 = Wm1
            if cg1 < 0:
                cg1 = 0
            elif cg1 > Wm1:
                cg1 = Wm1
            roff = rg * W
            grounded = bool(wf[roff + cg0] or wf[roff + cg1])

        vy += 0.5
        vx *= 0.5 if grounded else 0.95

        steps = 2 if (vx > 14.0 or vx < -14.0 or vy > 14.0 or vy < -14.0) else 1
        svx = vx * 0.5 if steps == 2 else vx
        svy = vy * 0.5 if steps == 2 else vy

        for _ in range(steps):
            if svx != 0.0:
                nx = x + svx
                cx0 = int((nx - 14.0) // 32.0)
                cx1 = int((nx + 14.0) // 32.0)
                ry0 = int((y - 14.0) // 32.0)
                ry1 = int((y + 14.0) // 32.0)
                if cx0 < 0: cx0 = 0
                elif cx0 > Wm1: cx0 = Wm1
                if cx1 < 0: cx1 = 0
                elif cx1 > Wm1: cx1 = Wm1
                if ry0 < 0: ry0 = 0
                elif ry0 > Hm1: ry0 = Hm1
                if ry1 < 0: ry1 = 0
                elif ry1 > Hm1: ry1 = Hm1
                if wf[ry0 * W + cx0] or wf[ry0 * W + cx1] or wf[ry1 * W + cx0] or wf[ry1 * W + cx1]:
                    vx = 0.0
                    svx = 0.0
                else:
                    x = nx

            if svy != 0.0:
                ny = y + svy
                cx0 = int((x - 14.0) // 32.0)
                cx1 = int((x + 14.0) // 32.0)
                ry0 = int((ny - 14.0) // 32.0)
                ry1 = int((ny + 14.0) // 32.0)
                if cx0 < 0: cx0 = 0
                elif cx0 > Wm1: cx0 = Wm1
                if cx1 < 0: cx1 = 0
                elif cx1 > Wm1: cx1 = Wm1
                if ry0 < 0: ry0 = 0
                elif ry0 > Hm1: ry0 = Hm1
                if ry1 < 0: ry1 = 0
                elif ry1 > Hm1: ry1 = Hm1
                if wf[ry0 * W + cx0] or wf[ry0 * W + cx1] or wf[ry1 * W + cx0] or wf[ry1 * W + cx1]:
                    vy = 0.0
                    svy = 0.0
                else:
                    y = ny

            if y >= max_y:
                return -1, 0, t, x, y

            # Inlined 4-corner + center spike/death check
            sc0 = int((x - margin) // 32.0)
            sc1 = int((x + margin) // 32.0)
            sr0 = int((y - margin) // 32.0)
            sr1 = int((y + margin) // 32.0)
            if sr1 > Hm1:
                return -1, 0, t, x, y
            if sr0 >= 0 and sc0 >= 0 and sc1 <= Wm1:
                i00 = sr0 * W + sc0
                i01 = sr0 * W + sc1
                i10 = sr1 * W + sc0
                i11 = sr1 * W + sc1
                im = int(y // 32.0) * W + int(x // 32.0)
                pts = sf[im]
                p2 = sf[i00]
                if p2 > pts: pts = p2
                p2 = sf[i01]
                if p2 > pts: pts = p2
                p2 = sf[i10]
                if p2 > pts: pts = p2
                p2 = sf[i11]
                if p2 > pts: pts = p2
                if pts > 0:
                    return 1, pts, t, x, y
                if df[im] or df[i00] or df[i01] or df[i10] or df[i11]:
                    return -1, 0, t, x, y

        if grounded and -0.2 < vx < 0.2 and -0.6 < vy < 0.6:
            return 0, 0, t, x, y

    return 0, 0, max_ticks, x, y


def simulate_self_hazard(
    topo: Topology,
    x: float,
    y: float,
    vx: float,
    vy: float,
    direction: int,
    do_jump_now: bool,
    air_jump_used: bool,
    hook_mode: int,
    hook_x: float,
    hook_y: float,
    ticks: int = 20,
    margin: float = 15.5,
) -> tuple[bool, int, float, float]:
    """Conservative forward simulation of our own tee for `ticks`.

    `hook_mode`:
        0 -> no hook force
        1 -> attached to SOLID wall at (hook_x, hook_y)
        2 -> attached to another player at (hook_x, hook_y) (applies recoil pull on us!)
    """
    W = topo.width
    H = topo.height
    Wm1 = W - 1
    Hm1 = H - 1
    wf = topo.wall_flat
    sf = topo.spike_flat
    df = topo.death_flat
    tf = topo.trap_flat
    dtd = topo.drop_to_death_flat
    dth = topo.drop_to_hazard_flat
    max_y = Hm1 * 32.0

    jumped_air = air_jump_used

    for t in range(1, ticks + 1):
        rg = int((y + 15.0) // 32.0)
        if rg < 0:
            grounded = False
        else:
            if rg > Hm1:
                rg = Hm1
            cg0 = int((x - 14.0) // 32.0)
            cg1 = int((x + 14.0) // 32.0)
            if cg0 < 0: cg0 = 0
            elif cg0 > Wm1: cg0 = Wm1
            if cg1 < 0: cg1 = 0
            elif cg1 > Wm1: cg1 = Wm1
            roff = rg * W
            grounded = bool(wf[roff + cg0] or wf[roff + cg1])

        if grounded:
            jumped_air = False

        if t == 1 and do_jump_now:
            if grounded:
                vy = -GROUND_JUMP_IMPULSE
                grounded = False
            elif not jumped_air:
                vy = -AIR_JUMP_IMPULSE
                jumped_air = True

        vy += 0.5

        if grounded:
            accel, max_spd, fric = 2.0, 10.0, 0.5
        else:
            accel, max_spd, fric = 1.5, 5.0, 0.95

        if direction < 0:
            if vx > -max_spd:
                vx = vx - accel if vx - accel > -max_spd else -max_spd
        elif direction > 0:
            if vx < max_spd:
                vx = vx + accel if vx + accel < max_spd else max_spd
        else:
            vx *= fric

        if hook_mode == 1:
            hdx = hook_x - x
            hdy = hook_y - y
            hd = math.hypot(hdx, hdy)
            if hd > 42.0:
                ux, uy = hdx / hd, hdy / hd
                proj = vx * ux + vy * uy
                if proj < HOOK_DRAG_SPEED:
                    add = HOOK_DRAG_SPEED - proj
                    if add > HOOK_DRAG_ACCEL:
                        add = HOOK_DRAG_ACCEL
                    vx += ux * add
                    vy += uy * add
        elif hook_mode == 2:
            # PlayerHooking recoil pulls us toward the hooked player!
            hdx = hook_x - x
            hdy = hook_y - y
            hd = math.hypot(hdx, hdy)
            if hd > 42.0:
                vx += (hdx / hd) * PLAYER_HOOK_RECOIL
                vy += (hdy / hd) * PLAYER_HOOK_RECOIL

        steps = 2 if (vx > 14.0 or vx < -14.0 or vy > 14.0 or vy < -14.0) else 1
        svx = vx * 0.5 if steps == 2 else vx
        svy = vy * 0.5 if steps == 2 else vy

        for _ in range(steps):
            if svx != 0.0:
                nx = x + svx
                cx0 = int((nx - 14.0) // 32.0)
                cx1 = int((nx + 14.0) // 32.0)
                ry0 = int((y - 14.0) // 32.0)
                ry1 = int((y + 14.0) // 32.0)
                if cx0 < 0: cx0 = 0
                elif cx0 > Wm1: cx0 = Wm1
                if cx1 < 0: cx1 = 0
                elif cx1 > Wm1: cx1 = Wm1
                if ry0 < 0: ry0 = 0
                elif ry0 > Hm1: ry0 = Hm1
                if ry1 < 0: ry1 = 0
                elif ry1 > Hm1: ry1 = Hm1
                if wf[ry0 * W + cx0] or wf[ry0 * W + cx1] or wf[ry1 * W + cx0] or wf[ry1 * W + cx1]:
                    vx = 0.0
                    svx = 0.0
                else:
                    x = nx

            if svy != 0.0:
                ny = y + svy
                cx0 = int((x - 14.0) // 32.0)
                cx1 = int((x + 14.0) // 32.0)
                ry0 = int((ny - 14.0) // 32.0)
                ry1 = int((ny + 14.0) // 32.0)
                if cx0 < 0: cx0 = 0
                elif cx0 > Wm1: cx0 = Wm1
                if cx1 < 0: cx1 = 0
                elif cx1 > Wm1: cx1 = Wm1
                if ry0 < 0: ry0 = 0
                elif ry0 > Hm1: ry0 = Hm1
                if ry1 < 0: ry1 = 0
                elif ry1 > Hm1: ry1 = Hm1
                if wf[ry0 * W + cx0] or wf[ry0 * W + cx1] or wf[ry1 * W + cx0] or wf[ry1 * W + cx1]:
                    vy = 0.0
                    svy = 0.0
                else:
                    y = ny

            if y >= max_y:
                return True, t, x, y

            sc0 = int((x - margin) // 32.0)
            sc1 = int((x + margin) // 32.0)
            sr0 = int((y - margin) // 32.0)
            sr1 = int((y + margin) // 32.0)
            if sr1 > Hm1:
                return True, t, x, y
            if sr0 >= 0 and sc0 >= 0 and sc1 <= Wm1:
                i00 = sr0 * W + sc0
                i01 = sr0 * W + sc1
                i10 = sr1 * W + sc0
                i11 = sr1 * W + sc1
                im = int(y // 32.0) * W + int(x // 32.0)
                if (
                    sf[im] or sf[i00] or sf[i01] or sf[i10] or sf[i11]
                    or df[im] or df[i00] or df[i01] or df[i10] or df[i11]
                ):
                    return True, t, x, y

        c_mid = int(x // 32.0)
        r_mid = int(y // 32.0)
        if 0 <= r_mid <= Hm1 and 0 <= c_mid <= Wm1:
            if tf[r_mid * W + c_mid] and vy > -1.0 and hook_mode != 1:
                return True, t, x, y

    # End-of-rollout open-chasm / death-void check:
    # Prevents walking off deep death chasms (>20 ticks high) without a jump/grapple across!
    c_end = int(x // 32.0)
    r_end = int(y // 32.0)
    if 0 <= r_end <= Hm1 and 0 <= c_end <= Wm1 and hook_mode != 1:
        idx_end = r_end * W + c_end
        if vy > 3.0 and dtd[idx_end]:
            return True, ticks, x, y
        if vy > 4.5 and jumped_air and dth[idx_end]:
            return True, ticks, x, y

    return False, ticks, x, y


def ray_blocked_by_frozen(
    mx: float,
    my: float,
    tx: float,
    ty: float,
    frozen_positions: Sequence[tuple[float, float]],
    radius: float = 28.5,
) -> bool:
    """Returns True if any frozen player at (fx, fy) intercepts segment (mx, my) -> (tx, ty)."""
    if not frozen_positions:
        return False
    dx = tx - mx
    dy = ty - my
    seg_len2 = dx * dx + dy * dy
    if seg_len2 < 1.0:
        return False
    r2 = radius * radius
    for fx, fy in frozen_positions:
        px = fx - mx
        py = fy - my
        proj = (px * dx + py * dy) / seg_len2
        if proj <= 0.0 or proj >= 0.99:
            continue
        cx = proj * dx - px
        cy = proj * dy - py
        if cx * cx + cy * cy < r2:
            return True
    return False
