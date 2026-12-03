from math import floor
from typing import Protocol

EPSILON = 1e-9


class RasterTarget(Protocol):
    def set_pixel(self, x: int, y: int, intensity: float) -> None: ...


def step_line(x0: int, y0: int, x1: int, y1: int, target: RasterTarget) -> None:
    put = target.set_pixel
    dx = x1 - x0
    dy = y1 - y0
    if dx == 0 and dy == 0:
        put(x0, y0, 1.0)
        return
    if abs(dx) >= abs(dy):
        k = dy / dx
        step = 1 if dx > 0 else -1
        for x in range(x0, x1 + step, step):
            put(x, floor(y0 + k * (x - x0) + 0.5), 1.0)
    else:
        k = dx / dy
        step = 1 if dy > 0 else -1
        for y in range(y0, y1 + step, step):
            put(floor(x0 + k * (y - y0) + 0.5), y, 1.0)


def dda_line(x0: int, y0: int, x1: int, y1: int, target: RasterTarget) -> None:
    put = target.set_pixel
    dx = x1 - x0
    dy = y1 - y0
    n = max(abs(dx), abs(dy))
    if n == 0:
        put(x0, y0, 1.0)
        return
    x_inc = dx / n
    y_inc = dy / n
    x = float(x0)
    y = float(y0)
    for _ in range(n + 1):
        put(floor(x + 0.5), floor(y + 0.5), 1.0)
        x += x_inc
        y += y_inc


def bresenham_line(x0: int, y0: int, x1: int, y1: int, target: RasterTarget) -> None:
    put = target.set_pixel
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x1 >= x0 else -1
    sy = 1 if y1 >= y0 else -1
    x = x0
    y = y0
    if dy > dx:
        err = dy // 2
        for _ in range(dy + 1):
            put(x, y, 1.0)
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy
    else:
        err = dx // 2
        for _ in range(dx + 1):
            put(x, y, 1.0)
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx


def bresenham_circle(cx: int, cy: int, r: int, target: RasterTarget) -> None:
    put = target.set_pixel
    if r <= 0:
        put(cx, cy, 1.0)
        return
    x = 0
    y = r
    d = 3 - 2 * r
    while x <= y:
        put(cx + x, cy + y, 1.0)
        put(cx - x, cy + y, 1.0)
        put(cx + x, cy - y, 1.0)
        put(cx - x, cy - y, 1.0)
        if x != y:
            put(cx + y, cy + x, 1.0)
            put(cx - y, cy + x, 1.0)
            put(cx + y, cy - x, 1.0)
            put(cx - y, cy - x, 1.0)
        if d < 0:
            d += 4 * x + 6
        else:
            d += 4 * (x - y) + 10
            y -= 1
        x += 1


def _frac(value: float) -> float:
    return value - floor(value)


def _put_pair(put, steep: bool, major: int, minor: int, f: float, gap: float) -> None:
    near = (1.0 - f) * gap
    far = f * gap
    if steep:
        if near > EPSILON:
            put(minor, major, near)
        if far > EPSILON:
            put(minor + 1, major, far)
    else:
        if near > EPSILON:
            put(major, minor, near)
        if far > EPSILON:
            put(major, minor + 1, far)


def wu_line(x0: float, y0: float, x1: float, y1: float, target: RasterTarget) -> None:
    put = target.set_pixel
    if x0 == x1 and y0 == y1:
        put(floor(x0 + 0.5), floor(y0 + 0.5), 1.0)
        return
    steep = abs(y1 - y0) > abs(x1 - x0)
    if steep:
        x0, y0, x1, y1 = y0, x0, y1, x1
    if x0 > x1:
        x0, x1 = x1, x0
        y0, y1 = y1, y0
    dx = x1 - x0
    dy = y1 - y0
    gradient = dy / dx if dx != 0 else 1.0

    x_end = floor(x0 + 0.5)
    y_end = y0 + gradient * (x_end - x0)
    first = x_end
    _put_pair(put, steep, x_end, floor(y_end), _frac(y_end), 1.0 - _frac(x0 + 0.5))
    inter = y_end + gradient

    x_end = floor(x1 + 0.5)
    y_end = y1 + gradient * (x_end - x1)
    last = x_end
    _put_pair(put, steep, x_end, floor(y_end), _frac(y_end), _frac(x1 + 0.5))

    if steep:
        for major in range(first + 1, last):
            base = floor(inter)
            f = inter - base
            if 1.0 - f > EPSILON:
                put(base, major, 1.0 - f)
            if f > EPSILON:
                put(base + 1, major, f)
            inter += gradient
    else:
        for major in range(first + 1, last):
            base = floor(inter)
            f = inter - base
            if 1.0 - f > EPSILON:
                put(major, base, 1.0 - f)
            if f > EPSILON:
                put(major, base + 1, f)
            inter += gradient


ORIENTATIONS = ("up", "down", "left", "right")


def _put_parabola(put, orientation: str, cx: int, cy: int, u: int, v: int) -> None:
    if orientation == "up":
        put(cx + u, cy + v, 1.0)
        if u:
            put(cx - u, cy + v, 1.0)
    elif orientation == "down":
        put(cx + u, cy - v, 1.0)
        if u:
            put(cx - u, cy - v, 1.0)
    elif orientation == "right":
        put(cx + v, cy + u, 1.0)
        if u:
            put(cx + v, cy - u, 1.0)
    else:
        put(cx - v, cy + u, 1.0)
        if u:
            put(cx - v, cy - u, 1.0)


def castle_pitteway_parabola(
    cx: int, cy: int, p: int, height: int, target: RasterTarget, orientation: str = "up"
) -> None:
    if p <= 0:
        raise ValueError("p must be positive")
    if orientation not in ORIENTATIONS:
        raise ValueError("unknown orientation")
    put = target.set_pixel
    x = 0
    y = 0
    _put_parabola(put, orientation, cx, cy, x, y)
    d = 1 - 2 * p
    while x < 2 * p and y < height:
        if d < 0:
            d += 2 * x + 3
        else:
            d += 2 * x + 3 - 4 * p
            y += 1
        x += 1
        _put_parabola(put, orientation, cx, cy, x, y)
    d = (2 * x + 1) ** 2 - 16 * p * (y + 1)
    while y < height:
        if d < 0:
            d += 8 * x + 8 - 16 * p
            x += 1
        else:
            d -= 16 * p
        y += 1
        _put_parabola(put, orientation, cx, cy, x, y)
