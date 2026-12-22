"""Generate 1 fixed and 3 random exits for a rectangular SPH room.

Research geometry filter, NOT a building-code compliance certificate.
All coordinates and widths are in metres.
"""
from __future__ import annotations

import math
from itertools import combinations
import numpy as np


def wall_length(side: str, width: float, height: float) -> float:
    return height if side in ('left', 'right') else width


def endpoints(exit_info: dict, width: float, height: float):
    side, a, b = exit_info['side'], exit_info['start'], exit_info['end']
    if side == 'bottom':
        return ((a, 0.), (b, 0.))
    if side == 'top':
        return ((a, height), (b, height))
    if side == 'left':
        return ((0., a), (0., b))
    if side == 'right':
        return ((width, a), (width, b))
    raise ValueError(f'Unknown wall: {side}')


def segment_distance(a: dict, b: dict, width: float, height: float) -> float:
    """Shortest Euclidean distance between two axis-aligned doorway segments."""
    p1, p2 = endpoints(a, width, height)
    q1, q2 = endpoints(b, width, height)
    ax0, ax1 = sorted([p1[0], p2[0]])
    ay0, ay1 = sorted([p1[1], p2[1]])
    bx0, bx1 = sorted([q1[0], q2[0]])
    by0, by1 = sorted([q1[1], q2[1]])
    dx = max(ax0 - bx1, bx0 - ax1, 0.)
    dy = max(ay0 - by1, by0 - ay1, 0.)
    return math.hypot(dx, dy)


def is_valid_layout(exits: list[dict], width: float, height: float,
                    corner_margin: float = 1.0,
                    min_same_wall_gap: float = 2.0,
                    min_all_exit_gap: float = 2.0,
                    separation_fraction: float = 0.5) -> bool:
    """Partial geometric screen: not a full building-code or egress review.

    Requires at least one exit pair separated by >= fraction of room diagonal,
    plus optional stricter research spacing constraints.
    """
    if len(exits) != 4:
        return False
    for e in exits:
        if e['side'] not in ('left', 'right', 'top', 'bottom'):
            return False
        L = wall_length(e['side'], width, height)
        if not (corner_margin <= e['start'] < e['end'] <= L-corner_margin):
            return False
    for a, b in combinations(exits, 2):
        d = segment_distance(a, b, width, height)
        if d < min_all_exit_gap:
            return False
        if a['side'] == b['side']:
            if b['start'] >= a['end']:
                gap = b['start'] - a['end']
            elif a['start'] >= b['end']:
                gap = a['start'] - b['end']
            else:
                return False
            if gap < min_same_wall_gap:
                return False
    required_sep = separation_fraction * math.hypot(width, height)
    return any(segment_distance(a,b,width,height) >= required_sep
               for a,b in combinations(exits,2))


def generate_layout(width: float = 20., height: float = 20.,
                    door_width: float = 1.2, seed: int = 42,
                    corner_margin: float = 1.,
                    min_same_wall_gap: float = 2.,
                    min_all_exit_gap: float = 2.,
                    separation_fraction: float = .5,
                    max_attempts: int = 20000) -> list[dict]:
    """Fixed bottom-center exit; 3 randomized emergency doors.

    Returns dictionaries compatible with the previous sim.exits format.
    """
    if width <= 0 or height <= 0 or door_width <= 0:
        raise ValueError('Room dimensions and door width must be positive.')
    if separation_fraction <= 0 or separation_fraction > 1:
        raise ValueError('separation_fraction must be in (0, 1].')
    rng = np.random.default_rng(seed)
    fixed = {'side':'bottom', 'start':(width-door_width)/2,
             'end':(width+door_width)/2, 'count':0, 'kind':'normal'}
    for _ in range(max_attempts):
        result = [fixed.copy()]
        for idx in range(3):
            side = str(rng.choice(('left','right','top','bottom')))
            L = wall_length(side, width, height)
            available = L - 2*corner_margin - door_width
            if available < 0:
                break
            start = float(rng.uniform(corner_margin, L-corner_margin-door_width))
            result.append({'side':side,'start':start,'end':start+door_width,
                           'count':0,'kind':'emergency','id':idx+1})
        if is_valid_layout(result,width,height,corner_margin,
                           min_same_wall_gap,min_all_exit_gap,separation_fraction):
            return result
    raise RuntimeError('No candidate layout found. Try relaxing research spacing or changing room size.')


if __name__ == '__main__':
    width, height = 20., 20.
    for seed in (42, 43, 44):
        layout = generate_layout(width=width, height=height, seed=seed)
        print(f'\nSeed {seed}:')
        for i,e in enumerate(layout):
            print(f"  Exit {i}: {e['kind']:9} {e['side']:6} "
                  f"[{e['start']:.2f}, {e['end']:.2f}] m")
        print('  Geometry filter passed:', is_valid_layout(layout,width,height))
