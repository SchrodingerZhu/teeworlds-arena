"""Exact DDNet / solofng physics, raycasting, bounce-laser, and ballistic simulation."""

from __future__ import annotations

import math

from map_intel import MapIntel, TILE

# Verified exact DDNet solofng physics constants
PHYS_HALF = 14.0  # Tee half-size (28x28 collision box)
TEE_RADIUS = 28.0  # Laser / hook hit radius
LASER_REACH = 800.0
LASER_MAX_HIT_DIST = 825.0  # 800 reach + 28 hitbox minus 3px safety margin
LASER_BOUNCE_DELAY = 8  # 150ms = 7.5 -> 8 ticks
HOOK_LENGTH = 380.0
HOOK_SAFE_RANGE = 372.0
HOOK_SPEED = 80.0
HAMMER_RANGE = 62.5  # Verified empirically: hits at 61.6, misses at 64.0
HAMMER_SCALE_X = 16.95  # Verified empirically for sv_fng_hammer = 1
HAMMER_SCALE_Y = 12.35
AIR_FRICTION = 0.95
GROUND_FRICTION = 0.50
GRAVITY = 0.50
GROUND_JUMP = 13.2
AIR_JUMP = 12.0


def raycast_solid(
    intel: MapIntel,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    max_dist: float,
) -> tuple[bool, float, float, float, float, float, int]:
    """Exact grid DDA raycast against solid tiles (SOLID & UNHOOKABLE).

    Returns (hit, hx, hy, nx, ny, dist, tile_type).
    """
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return False, x0, y0, 0.0, 0.0, 0.0, 0
    inv = 1.0 / length
    ux, uy = dx * inv, dy * inv

    W, H = intel.width, intel.height
    solid_b = intel.solid_flat
    tiles_b = intel.tiles_flat

    col = int(math.floor(x0 / TILE))
    row = int(math.floor(y0 / TILE))

    if ux > 1e-9:
        step_x = 1
        t_max_x = ((col + 1) * TILE - x0) / ux
        t_delta_x = TILE / ux
    elif ux < -1e-9:
        step_x = -1
        t_max_x = (col * TILE - x0) / ux
        t_delta_x = -TILE / ux
    else:
        step_x = 0
        t_max_x = 1e18
        t_delta_x = 1e18

    if uy > 1e-9:
        step_y = 1
        t_max_y = ((row + 1) * TILE - y0) / uy
        t_delta_y = TILE / uy
    elif uy < -1e-9:
        step_y = -1
        t_max_y = (row * TILE - y0) / uy
        t_delta_y = -TILE / uy
    else:
        step_y = 0
        t_max_y = 1e18
        t_delta_y = 1e18

    t = 0.0
    nx = 0.0
    ny = 0.0
    while t <= max_dist:
        if 0 <= row < H and 0 <= col < W:
            idx = row * W + col
            if solid_b[idx]:
                hx = x0 + ux * t
                hy = y0 + uy * t
                return True, hx, hy, nx, ny, t, tiles_b[idx]
        else:
            hx = x0 + ux * t
            hy = y0 + uy * t
            return True, hx, hy, nx, ny, t, 3  # UNHOOKABLE out of bounds

        if t_max_x < t_max_y:
            t = t_max_x
            t_max_x += t_delta_x
            col += step_x
            nx = -float(step_x)
            ny = 0.0
        else:
            t = t_max_y
            t_max_y += t_delta_y
            row += step_y
            nx = 0.0
            ny = -float(step_y)

    return False, x0 + ux * max_dist, y0 + uy * max_dist, 0.0, 0.0, max_dist, 0


def segment_blocked_by_player(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    blockers: list[tuple[float, float]],
    radius: float = 28.5,
) -> bool:
    """True if any blocker point lies within `radius` of segment a->b (excluding endpoints)."""
    abx = bx - ax
    aby = by - ay
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-6:
        return False
    r2 = radius * radius
    inv_ab2 = 1.0 / ab2
    for px, py in blockers:
        apx = px - ax
        apy = py - ay
        proj = (apx * abx + apy * aby) * inv_ab2
        if 0.01 < proj < 0.99:
            cx = ax + abx * proj - px
            cy = ay + aby * proj - py
            if cx * cx + cy * cy <= r2:
                return True
    return False


def find_clear_laser_aim(
    intel: MapIntel,
    mx: float,
    my: float,
    tx: float,
    ty: float,
    blockers: list[tuple[float, float]],
) -> tuple[float, float] | None:
    """Returns (aim_x, aim_y) to hit target (tx, ty) avoiding walls & frozen-body blockers.

    Tries direct centerline first, then ±16px / ±23px perpendicular offsets to thread
    past frozen bodies or corner lips while staying inside target's 28px hitbox!
    """
    dx = tx - mx
    dy = ty - my
    dist = math.hypot(dx, dy)
    if dist < 1e-3 or dist > LASER_MAX_HIT_DIST:
        return None

    m = intel.map
    # 1. Direct centerline
    if m.line_of_sight((mx, my), (tx, ty)):
        if not blockers or not segment_blocked_by_player(mx, my, tx, ty, blockers, 28.5):
            return dx, dy

    # 2. Perpendicular offsets within target's 28px hitbox (skip if way too close)
    if dist > 40.0:
        inv = 1.0 / dist
        px = -dy * inv
        py = dx * inv
        for off in (15.0, -15.0, 22.0, -22.0):
            ox = tx + px * off
            oy = ty + py * off
            if math.hypot(ox - mx, oy - my) <= LASER_REACH:
                if m.line_of_sight((mx, my), (ox, oy)):
                    if not blockers or not segment_blocked_by_player(mx, my, ox, oy, blockers, 28.5):
                        return ox - mx, oy - my
    return None


def predict_player_pos(
    intel: MapIntel,
    x: float,
    y: float,
    vx: float,
    vy: float,
    grounded: int,
    frozen: bool,
    ticks: int,
) -> tuple[float, float]:
    """Fast physics prediction of a player's position after `ticks` ticks."""
    W, H = intel.width, intel.height
    solid_b = intel.solid_flat
    px, py = x, y
    pvx, pvy = vx, vy
    gnd = bool(grounded)
    for _ in range(ticks):
        if not gnd:
            pvy += GRAVITY
            if frozen:
                pvx *= AIR_FRICTION
        elif frozen:
            pvx *= GROUND_FRICTION
        # Move X
        nx = px + pvx
        c_test = int((nx + (PHYS_HALF if pvx >= 0 else -PHYS_HALF)) // TILE)
        r_top = int((py - PHYS_HALF + 1.0) // TILE)
        r_bot = int((py + PHYS_HALF - 1.0) // TILE)
        blocked_x = False
        if 0 <= c_test < W:
            for r in (r_top, r_bot):
                if 0 <= r < H and solid_b[r * W + c_test]:
                    blocked_x = True
                    break
        else:
            blocked_x = True
        if blocked_x:
            pvx = 0.0
        else:
            px = nx

        # Move Y
        ny = py + pvy
        r_test = int((ny + (PHYS_HALF if pvy >= 0 else -PHYS_HALF)) // TILE)
        c_l = int((px - PHYS_HALF + 1.0) // TILE)
        c_r = int((px + PHYS_HALF - 1.0) // TILE)
        blocked_y = False
        if 0 <= r_test < H:
            for c in (c_l, c_r):
                if 0 <= c < W and solid_b[r_test * W + c]:
                    blocked_y = True
                    break
        else:
            blocked_y = True
        if blocked_y:
            if pvy > 0:
                gnd = True
            pvy = 0.0
        else:
            py = ny
            # Check still grounded
            r_below = int((py + PHYS_HALF + 1.5) // TILE)
            gnd = False
            if 0 <= r_below < H:
                for c in (c_l, c_r):
                    if 0 <= c < W and solid_b[r_below * W + c]:
                        gnd = True
                        break
    return px, py


def find_bounce_laser_aim(
    intel: MapIntel,
    mx: float,
    my: float,
    tx: float,
    ty: float,
    tvx: float,
    tvy: float,
    t_grounded: int,
    blockers: list[tuple[float, float]],
) -> tuple[float, float] | None:
    """Analytic 1-bounce bank-shot laser solver!

    Predicts enemy position 8 ticks ahead (exact DDNet LaserBounceDelay = 150ms = 8 ticks),
    finds nearby horizontal (floor/ceiling) and vertical (left/right wall) reflection planes,
    computes exact mirror reflection, and verifies total path <= 795, unobstructed bounce &
    post-bounce segment, and no frozen-body blocking.
    """
    if math.hypot(tx - mx, ty - my) > 760.0:
        return None

    # Predict enemy position at bounce impact time (+8 ticks)
    px, py = predict_player_pos(intel, tx, ty, tvx, tvy, t_grounded, False, LASER_BOUNCE_DELAY)
    if math.hypot(px - mx, py - my) > 770.0:
        return None

    # Collect candidate plane coordinates by short probe rays from midpoint & both endpoints
    mid_x = 0.5 * (mx + px)
    mid_y = 0.5 * (my + py)
    y_planes: list[float] = []
    x_planes: list[float] = []

    # Probe down, up, left, right from midpoint, endpoints, AND the two L-corners (mx, py) / (px, my)
    # so we always discover reflecting walls around 90-degree corners even when midpoint is inside a wall!
    for ox, oy in ((mid_x, mid_y), (mx, my), (px, py), (mx, py), (px, my)):
        if intel.is_solid(ox, oy):
            continue
        # Down (floor) and Up (ceiling)
        for dy_probe in (1.0, -1.0):
            hit, hx, hy, _, ny, _, _ = raycast_solid(intel, ox, oy, 0.0, dy_probe, 360.0)
            if hit and abs(ny) > 0.5:
                if all(abs(hy - yp) > 8.0 for yp in y_planes):
                    y_planes.append(hy)
        # Right and Left walls
        for dx_probe in (1.0, -1.0):
            hit, hx, hy, nx, _, _, _ = raycast_solid(intel, ox, oy, dx_probe, 0.0, 360.0)
            if hit and abs(nx) > 0.5:
                if all(abs(hx - xp) > 8.0 for xp in x_planes):
                    x_planes.append(hx)

    # Test horizontal reflection planes (floors & ceilings): mirror y -> 2*yp - py
    for yp in y_planes:
        # Both shooter and target must be on the same side of the plane
        if (my - yp) * (py - yp) <= 0.0:
            continue
        mirror_y = 2.0 * yp - py
        adx = px - mx
        ady = mirror_y - my
        total_len = math.hypot(adx, ady)
        if total_len > 792.0 or total_len < 32.0:
            continue
        hit, bx, by, nx, ny, d1, _ = raycast_solid(intel, mx, my, adx, ady, total_len)
        if not hit or abs(ny) < 0.5 or abs(by - yp) > 3.0:
            continue
        rem = 795.0 - d1
        d2 = math.hypot(px - bx, py - by)
        if d2 > rem or d2 < 8.0:
            continue
        # Step 2px off wall along normal to avoid self-intersection on leg 2
        bxs = bx + nx * 2.0
        bys = by + ny * 2.0
        # Verify leg 1 & leg 2 have no frozen-body blockers and leg 2 has clear LOS
        if blockers and segment_blocked_by_player(mx, my, bx, by, blockers, 28.0):
            continue
        if not intel.map.line_of_sight((bxs, bys), (px, py)):
            continue
        if blockers and segment_blocked_by_player(bxs, bys, px, py, blockers, 28.0):
            continue
        return adx, ady

    # Test vertical reflection planes (walls): mirror x -> 2*xp - px
    for xp in x_planes:
        if (mx - xp) * (px - xp) <= 0.0:
            continue
        mirror_x = 2.0 * xp - px
        adx = mirror_x - mx
        ady = py - my
        total_len = math.hypot(adx, ady)
        if total_len > 792.0 or total_len < 32.0:
            continue
        hit, bx, by, nx, ny, d1, _ = raycast_solid(intel, mx, my, adx, ady, total_len)
        if not hit or abs(nx) < 0.5 or abs(bx - xp) > 3.0:
            continue
        rem = 795.0 - d1
        d2 = math.hypot(px - bx, py - by)
        if d2 > rem or d2 < 8.0:
            continue
        bxs = bx + nx * 2.0
        bys = by + ny * 2.0
        if blockers and segment_blocked_by_player(mx, my, bx, by, blockers, 28.0):
            continue
        if not intel.map.line_of_sight((bxs, bys), (px, py)):
            continue
        if blockers and segment_blocked_by_player(bxs, bys, px, py, blockers, 28.0):
            continue
        return adx, ady

    return None


def sim_frozen_ballistic(
    intel: MapIntel,
    x: float,
    y: float,
    vx: float,
    vy: float,
    max_ticks: int = 42,
) -> tuple[int, int, int, float, float]:
    """Simulate a frozen tee's exact ballistic trajectory under DDNet physics.

    Returns (outcome, points, hit_tick, end_x, end_y):
      outcome: 0 = SAFE (stops/survives), 1 = SPIKE, 2 = DEATH
      points:  SPIKE_POINTS if outcome == 1, else 0
      hit_tick: tick index of hazard hit (or ticks simulated)
    """
    W, H = intel.width, intel.height
    solid_b = intel.solid_flat
    spike_b = intel.spike_pts_flat
    death_b = intel.death_flat

    px, py = x, y
    pvx, pvy = vx, vy

    # Quick check if grounded initially
    r_b = int((py + PHYS_HALF + 1.5) // TILE)
    c_l = int((px - PHYS_HALF + 1.0) // TILE)
    c_r = int((px + PHYS_HALF - 1.0) // TILE)
    gnd = False
    if 0 <= r_b < H:
        if (0 <= c_l < W and solid_b[r_b * W + c_l]) or (0 <= c_r < W and solid_b[r_b * W + c_r]):
            gnd = True

    for t in range(1, max_ticks + 1):
        # Apply gravity & friction
        pvy += GRAVITY
        if gnd:
            pvx *= GROUND_FRICTION
        else:
            pvx *= AIR_FRICTION

        # Move X with solid collision
        nx = px + pvx
        c_test = int((nx + (PHYS_HALF if pvx >= 0.0 else -PHYS_HALF)) // TILE)
        r_top = int((py - PHYS_HALF + 1.5) // TILE)
        r_bot = int((py + PHYS_HALF - 1.5) // TILE)
        hit_x = False
        if 0 <= c_test < W:
            if (0 <= r_top < H and solid_b[r_top * W + c_test]) or (0 <= r_bot < H and solid_b[r_bot * W + c_test]):
                hit_x = True
        else:
            hit_x = True
        if hit_x:
            if pvx > 0.0:
                px = c_test * TILE - PHYS_HALF - 0.1
            elif pvx < 0.0:
                px = (c_test + 1) * TILE + PHYS_HALF + 0.1
            pvx = 0.0
        else:
            px = nx

        # Move Y with solid collision
        ny = py + pvy
        r_test = int((ny + (PHYS_HALF if pvy >= 0.0 else -PHYS_HALF)) // TILE)
        c_l = int((px - PHYS_HALF + 1.5) // TILE)
        c_r = int((px + PHYS_HALF - 1.5) // TILE)
        hit_y = False
        if 0 <= r_test < H:
            if (0 <= c_l < W and solid_b[r_test * W + c_l]) or (0 <= c_r < W and solid_b[r_test * W + c_r]):
                hit_y = True
        else:
            hit_y = True
        if hit_y:
            if pvy > 0.0:
                py = r_test * TILE - PHYS_HALF - 0.1
                gnd = True
            elif pvy < 0.0:
                py = (r_test + 1) * TILE + PHYS_HALF + 0.1
                gnd = False
            pvy = 0.0
        else:
            py = ny
            gnd = False

        # Check spike / death collision at tee center (exact DDNet fng check uses tee center / tight box)
        c_mid = int(px // TILE)
        r_mid = int(py // TILE)
        if 0 <= r_mid < H and 0 <= c_mid < W:
            idx = r_mid * W + c_mid
            pts = spike_b[idx]
            if pts:
                return 1, pts, t, px, py
            if death_b[idx]:
                return 2, 0, t, px, py
            # Also check 10px corners for spike hits (DDNet checks GetCollisionAt around tee corners)
            for dr_o, dc_o in ((-10.0, 0.0), (10.0, 0.0), (0.0, -10.0), (0.0, 10.0)):
                cc = int((px + dc_o) // TILE)
                rr = int((py + dr_o) // TILE)
                if 0 <= rr < H and 0 <= cc < W:
                    i2 = rr * W + cc
                    p2 = spike_b[i2]
                    if p2:
                        return 1, p2, t, px, py
                    if death_b[i2]:
                        return 2, 0, t, px, py
        else:
            return 2, 0, t, px, py

        # Early stop if completely stationary on ground
        if gnd and abs(pvx) < 0.15 and abs(pvy) < 0.15:
            return 0, 0, t, px, py

    # Terminal fall check: if still falling fast straight over DEATH (even >1000px drop!), report DEATH!
    if not gnd and pvy > 2.5:
        c_mid = max(0, min(W - 1, int(px // TILE)))
        r_mid = max(0, min(H - 1, int(py // TILE)))
        fhp = intel.fall_hazard_pts_flat[r_mid * W + c_mid]
        if fhp == 255 and abs(pvx) < 3.5:
            return 2, 0, max_ticks, px, py
        if 0 < fhp < 255 and abs(pvx) < 2.0:
            return 1, fhp, max_ticks, px, py

    return 0, 0, max_ticks, px, py


def hammer_post_velocity(
    mx: float,
    my: float,
    vx_p: float,
    vy_p: float,
    vvx: float,
    vvy: float,
) -> tuple[float, float]:
    """Exact post-hammer velocity of a victim struck from (mx, my) under sv_fng_hammer=1."""
    rx = vx_p - mx
    ry = vy_p - my
    dist = math.hypot(rx, ry)
    if dist < 1e-4:
        nx, ny = 0.0, -1.0
    else:
        inv = 1.0 / dist
        nx, ny = rx * inv, ry * inv
    ux = nx
    uy = ny - 1.1
    ul = math.hypot(ux, uy) or 1.0
    ux /= ul
    uy /= ul
    return vvx + HAMMER_SCALE_X * ux, vvy - 1.0 + HAMMER_SCALE_Y * uy


def eval_hammer_shot_arc(
    intel: MapIntel,
    tier: int,
    mx: float,
    my: float,
    vx_p: float,
    vy_p: float,
    vvx: float,
    vvy: float,
    max_ticks: int = 48,
) -> tuple[int, int, int, float, float, int]:
    """Simulates hammering victim and also tracks the MINIMUM frozen-flow cost along the first 24 ticks!

    Returns (outcome, pts, hit_tick, end_x, end_y, min_arc_cost).
    """
    nvx, nvy = hammer_post_velocity(mx, my, vx_p, vy_p, vvx, vvy)
    W, H = intel.width, intel.height
    solid_b = intel.solid_flat
    spike_b = intel.spike_pts_flat
    death_b = intel.death_flat
    fdist = intel.frozen_dist.get(tier, intel.frozen_dist[0])

    px, py = vx_p, vy_p
    pvx, pvy = nvx, nvy
    min_cost = 65535

    for t in range(1, max_ticks + 1):
        pvy += GRAVITY
        pvx *= AIR_FRICTION
        # Move X
        nx = px + pvx
        c_test = int((nx + (PHYS_HALF if pvx >= 0.0 else -PHYS_HALF)) // TILE)
        r_top = int((py - PHYS_HALF + 1.5) // TILE)
        r_bot = int((py + PHYS_HALF - 1.5) // TILE)
        hit_x = False
        if 0 <= c_test < W:
            if (0 <= r_top < H and solid_b[r_top * W + c_test]) or (0 <= r_bot < H and solid_b[r_bot * W + c_test]):
                hit_x = True
        else:
            hit_x = True
        if hit_x:
            if pvx > 0.0:
                px = c_test * TILE - PHYS_HALF - 0.1
            elif pvx < 0.0:
                px = (c_test + 1) * TILE + PHYS_HALF + 0.1
            pvx = 0.0
        else:
            px = nx

        # Move Y
        ny = py + pvy
        r_test = int((ny + (PHYS_HALF if pvy >= 0.0 else -PHYS_HALF)) // TILE)
        c_l = int((px - PHYS_HALF + 1.5) // TILE)
        c_r = int((px + PHYS_HALF - 1.5) // TILE)
        hit_y = False
        if 0 <= r_test < H:
            if (0 <= c_l < W and solid_b[r_test * W + c_l]) or (0 <= c_r < W and solid_b[r_test * W + c_r]):
                hit_y = True
        else:
            hit_y = True
        gnd = False
        if hit_y:
            if pvy > 0.0:
                py = r_test * TILE - PHYS_HALF - 0.1
                gnd = True
            elif pvy < 0.0:
                py = (r_test + 1) * TILE + PHYS_HALF + 0.1
            pvy = 0.0
        else:
            py = ny

        c_mid = int(px // TILE)
        r_mid = int(py // TILE)
        if 0 <= r_mid < H and 0 <= c_mid < W:
            idx = r_mid * W + c_mid
            pts = spike_b[idx]
            if pts:
                return 1, pts, t, px, py, 0
            if death_b[idx]:
                return 2, 0, t, px, py, 65535
            for dr_o, dc_o in ((-10.0, 0.0), (10.0, 0.0), (0.0, -10.0), (0.0, 10.0)):
                cc = int((px + dc_o) // TILE)
                rr = int((py + dr_o) // TILE)
                if 0 <= rr < H and 0 <= cc < W:
                    i2 = rr * W + cc
                    p2 = spike_b[i2]
                    if p2:
                        return 1, p2, t, px, py, 0
                    if death_b[i2]:
                        return 2, 0, t, px, py, 65535
            # Only record mid-arc progress while FALLING (pvy > 1.0) or past apex (t >= 20),
            # so rising straight up on a backwards hammer NEVER looks like fake progress!
            if pvy > 1.0 and t >= 14 and py >= vy_p - 16.0:
                fc = fdist[idx]
                if fc < min_cost:
                    min_cost = fc
        else:
            return 2, 0, t, px, py, 65535

        if gnd:
            pvx *= GROUND_FRICTION
            if abs(pvx) < 0.2:
                fc = fdist[r_mid * W + c_mid]
                if fc < min_cost:
                    min_cost = fc
                return 0, 0, t, px, py, min_cost

    # Terminal fall check: if still falling fast straight into DEATH after max_ticks -> report DEATH!
    if not gnd and pvy > 2.5:
        c_mid = max(0, min(W - 1, int(px // TILE)))
        r_mid = max(0, min(H - 1, int(py // TILE)))
        fhp = intel.fall_hazard_pts_flat[r_mid * W + c_mid]
        if fhp == 255 and abs(pvx) < 3.5:
            return 2, 0, max_ticks, px, py, 65535
        if 0 < fhp < 255 and abs(pvx) < 2.0:
            return 1, fhp, max_ticks, px, py, 0

    return 0, 0, max_ticks, px, py, min_cost


def eval_hammer_shot(
    intel: MapIntel,
    mx: float,
    my: float,
    vx_p: float,
    vy_p: float,
    vvx: float,
    vvy: float,
    max_ticks: int = 44,
) -> tuple[int, int, int, float, float]:
    """Simulates hammering victim from (mx, my). Returns (outcome, pts, tick, end_x, end_y)."""
    nvx, nvy = hammer_post_velocity(mx, my, vx_p, vy_p, vvx, vvy)
    return sim_frozen_ballistic(intel, vx_p, vy_p, nvx, nvy, max_ticks)


def sim_self_step_safe(
    intel: MapIntel,
    x: float,
    y: float,
    vx: float,
    vy: float,
    direction: int,
    jump: int,
    grounded: int,
    ticks: int = 12,
) -> tuple[bool, int]:
    """Fast safety check: if we apply (direction, jump), do we touch a SPIKE or DEATH in `ticks`?

    Returns (is_safe, first_hazard_tick).
    """
    W, H = intel.width, intel.height
    solid_b = intel.solid_flat
    spike_b = intel.spike_pts_flat
    death_b = intel.death_flat

    px, py = x, y
    pvx, pvy = vx, vy
    gnd = bool(grounded)
    if jump:
        pvy = -GROUND_JUMP if gnd else -AIR_JUMP
        gnd = False

    for t in range(1, ticks + 1):
        pvy += GRAVITY
        if gnd:
            if direction:
                pvx += direction * 2.0
                if pvx > 10.0:
                    pvx = 10.0
                elif pvx < -10.0:
                    pvx = -10.0
            else:
                pvx *= GROUND_FRICTION
        else:
            if direction:
                pvx += direction * 1.5
                if direction > 0 and pvx > 5.0 and pvx > vx:
                    pvx = max(5.0, pvx * AIR_FRICTION)
                elif direction < 0 and pvx < -5.0 and pvx < vx:
                    pvx = min(-5.0, pvx * AIR_FRICTION)
            pvx *= AIR_FRICTION

        nx = px + pvx
        c_test = int((nx + (PHYS_HALF if pvx >= 0.0 else -PHYS_HALF)) // TILE)
        r_top = int((py - PHYS_HALF + 1.5) // TILE)
        r_bot = int((py + PHYS_HALF - 1.5) // TILE)
        hit_x = False
        if 0 <= c_test < W:
            if (0 <= r_top < H and solid_b[r_top * W + c_test]) or (0 <= r_bot < H and solid_b[r_bot * W + c_test]):
                hit_x = True
        else:
            hit_x = True
        if hit_x:
            pvx = 0.0
        else:
            px = nx

        ny = py + pvy
        r_test = int((ny + (PHYS_HALF if pvy >= 0.0 else -PHYS_HALF)) // TILE)
        c_l = int((px - PHYS_HALF + 1.5) // TILE)
        c_r = int((px + PHYS_HALF - 1.5) // TILE)
        hit_y = False
        if 0 <= r_test < H:
            if (0 <= c_l < W and solid_b[r_test * W + c_l]) or (0 <= c_r < W and solid_b[r_test * W + c_r]):
                hit_y = True
        else:
            hit_y = True
        if hit_y:
            if pvy > 0.0:
                py = r_test * TILE - PHYS_HALF - 0.1
                gnd = True
            else:
                py = (r_test + 1) * TILE + PHYS_HALF + 0.1
                gnd = False
            pvy = 0.0
        else:
            py = ny
            gnd = False

        # Conservative hazard box (±15px) for SELF safety so we never clip a spike edge!
        for oy in (-15.0, 0.0, 15.0):
            rr = int((py + oy) // TILE)
            if rr < 0 or rr >= H:
                return False, t
            row_off = rr * W
            for ox in (-15.0, 0.0, 15.0):
                cc = int((px + ox) // TILE)
                if cc < 0 or cc >= W:
                    return False, t
                idx = row_off + cc
                if spike_b[idx] or death_b[idx]:
                    return False, t

        if gnd:
            # Landed safely on solid ground
            return True, ticks

    return True, ticks
