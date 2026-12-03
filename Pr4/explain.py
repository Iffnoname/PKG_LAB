from math import floor

from raster_engine import (
    bresenham_circle,
    bresenham_line,
    castle_pitteway_parabola,
    dda_line,
    step_line,
    wu_line,
)
from virtual_grid import PixelRecorder

ROW_LIMIT = 80


def _n(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _cap(rows: list) -> list:
    if len(rows) <= ROW_LIMIT:
        return rows
    head = rows[: ROW_LIMIT - 1]
    head.append(f"... показано {ROW_LIMIT - 1} из {len(rows)} строк")
    return head


def _cells_line(function, *args) -> str:
    recorder = PixelRecorder()
    function(*args, recorder)
    cells = recorder.distinct()
    return f"Итого клеток: {len(cells)}"


def explain_step(x0, y0, x1, y1) -> list:
    dx = x1 - x0
    dy = y1 - y0
    lines = ["Пошаговый алгоритм", f"Δx = {dx}, Δy = {dy}"]
    if dx == 0 and dy == 0:
        return lines + ["Отрезок вырожден в точку", _cells_line(step_line, x0, y0, x1, y1)]
    rows = []
    if abs(dx) >= abs(dy):
        k = dy / dx
        lines.append(f"Ведущая ось X, k = Δy / Δx = {_n(k)}")
        lines.append("y = y0 + k · (x − x0), затем округление")
        step = 1 if dx > 0 else -1
        for x in range(x0, x1 + step, step):
            y = y0 + k * (x - x0)
            rows.append(f"x = {x}: y = {_n(y)} → {floor(y + 0.5)}, клетка ({x}, {floor(y + 0.5)})")
    else:
        k = dx / dy
        lines.append(f"Ведущая ось Y, k = Δx / Δy = {_n(k)}")
        lines.append("x = x0 + k · (y − y0), затем округление")
        step = 1 if dy > 0 else -1
        for y in range(y0, y1 + step, step):
            x = x0 + k * (y - y0)
            rows.append(f"y = {y}: x = {_n(x)} → {floor(x + 0.5)}, клетка ({floor(x + 0.5)}, {y})")
    return lines + _cap(rows) + [_cells_line(step_line, x0, y0, x1, y1)]


def explain_dda(x0, y0, x1, y1) -> list:
    dx = x1 - x0
    dy = y1 - y0
    n = max(abs(dx), abs(dy))
    lines = ["Алгоритм ЦДА", f"Δx = {dx}, Δy = {dy}, число шагов n = max(|Δx|, |Δy|) = {n}"]
    if n == 0:
        return lines + ["Отрезок вырожден в точку", _cells_line(dda_line, x0, y0, x1, y1)]
    x_inc = dx / n
    y_inc = dy / n
    lines.append(f"Приращения: Δx/n = {_n(x_inc)}, Δy/n = {_n(y_inc)}")
    x = float(x0)
    y = float(y0)
    rows = []
    for i in range(n + 1):
        rows.append(f"i = {i}: ({_n(x)}; {_n(y)}) → клетка ({floor(x + 0.5)}, {floor(y + 0.5)})")
        x += x_inc
        y += y_inc
    return lines + _cap(rows) + [_cells_line(dda_line, x0, y0, x1, y1)]


def explain_bresenham_line(x0, y0, x1, y1) -> list:
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x1 >= x0 else -1
    sy = 1 if y1 >= y0 else -1
    steep = dy > dx
    major, minor = (dy, dx) if steep else (dx, dy)
    lines = [
        "Алгоритм Брезенхема (отрезок)",
        f"|Δx| = {dx}, |Δy| = {dy}, знаки шагов: sx = {sx}, sy = {sy}",
        f"Ведущая ось {'Y' if steep else 'X'}: длина {major}, ошибка уменьшается на {minor}",
        f"Начальная ошибка err = ⌊{major} / 2⌋ = {major // 2}",
    ]
    err = major // 2
    x = x0
    y = y0
    rows = []
    for i in range(major + 1):
        rows.append(f"шаг {i}: клетка ({x}, {y}), err = {err}")
        err -= minor
        if err < 0:
            err += major
            if steep:
                x += sx
            else:
                y += sy
        if steep:
            y += sy
        else:
            x += sx
    return lines + _cap(rows) + [_cells_line(bresenham_line, x0, y0, x1, y1)]


def explain_wu(x0, y0, x1, y1) -> list:
    lines = ["Алгоритм Ву (сглаживание)"]
    steep = abs(y1 - y0) > abs(x1 - x0)
    lines.append(f"Ведущая ось {'Y' if steep else 'X'}")
    dx = x1 - x0
    dy = y1 - y0
    lead = dy if steep else dx
    other = dx if steep else dy
    if lead:
        lines.append(f"Градиент = {_n(other / lead)}")
    lines.append("Для дробной части f координаты: соседняя клетка получает 1 − f, следующая f")
    recorder = PixelRecorder()
    wu_line(x0, y0, x1, y1, recorder)
    rows = [
        f"клетка ({x}, {y}): α = {_n(i)}"
        for x, y, i in sorted(recorder.pixels, key=lambda p: (p[1], p[0]) if steep else (p[0], p[1]))
    ]
    return lines + _cap(rows) + [f"Итого клеток: {len(recorder.distinct())}"]


def explain_circle(cx, cy, r) -> list:
    lines = ["Алгоритм Брезенхема (окружность)", f"Центр ({cx}, {cy}), радиус {r}"]
    if r <= 0:
        return lines + ["Радиус нулевой, закрашивается центр", _cells_line(bresenham_circle, cx, cy, r)]
    x = 0
    y = r
    d = 3 - 2 * r
    lines.append(f"Начальная ошибка d = 3 − 2r = {d}")
    rows = []
    while x <= y:
        rows.append(f"x = {x}, y = {y}, d = {d}: смещения (±{x}, ±{y}) и (±{y}, ±{x})")
        if d < 0:
            d += 4 * x + 6
        else:
            d += 4 * (x - y) + 10
            y -= 1
        x += 1
    return lines + _cap(rows) + [_cells_line(bresenham_circle, cx, cy, r)]


def explain_parabola(cx, cy, p, height, orientation="up") -> list:
    lines = [
        "Алгоритм Кастла-Питвея (парабола x² = 4py)",
        f"Вершина ({cx}, {cy}), p = {p}, высота {height}, ориентация {orientation}",
    ]
    if p <= 0:
        return lines + ["Параметр p должен быть положительным"]
    x = 0
    y = 0
    d = 1 - 2 * p
    lines.append(f"Область 1 (наклон < 1, шаг по X): начальное d = 1 − 2p = {d}")
    rows = [f"({x}, {y})"]
    while x < 2 * p and y < height:
        if d < 0:
            d += 2 * x + 3
            move = "E"
        else:
            d += 2 * x + 3 - 4 * p
            y += 1
            move = "NE"
        x += 1
        rows.append(f"{move}: клетка ({x}, {y}), d = {d}")
    d = (2 * x + 1) ** 2 - 16 * p * (y + 1)
    rows.append(f"Переход к области 2 в ({x}, {y}): D = (2x + 1)² − 16p(y + 1) = {d}")
    while y < height:
        if d < 0:
            d += 8 * x + 8 - 16 * p
            x += 1
            move = "NE"
        else:
            d -= 16 * p
            move = "N"
        y += 1
        rows.append(f"{move}: клетка ({x}, {y}), D = {d}")
    recorder = PixelRecorder()
    castle_pitteway_parabola(cx, cy, p, height, recorder, orientation)
    return lines + _cap(rows) + [f"Итого клеток (обе ветви): {len(recorder.distinct())}"]
