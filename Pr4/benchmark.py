import csv
import gc
import random
from dataclasses import dataclass, field
from math import cos, pi, sin
from time import perf_counter
from typing import Callable, Optional

from raster_engine import bresenham_circle, bresenham_line, dda_line, step_line, wu_line
from virtual_grid import VirtualGrid

LINE_ALGORITHMS = {
    "Пошаговый": step_line,
    "ЦДА": dda_line,
    "Брезенхем": bresenham_line,
    "Ву": wu_line,
}

CIRCLE_NAME = "Брезенхем (окружность)"

ProgressCallback = Callable[[float, str], None]
CancelCallback = Callable[[], bool]


@dataclass
class BenchmarkConfig:
    segments: int = 100_000
    circles: int = 50_000
    chunks: int = 10
    repeats: int = 5
    max_length: int = 128
    max_radius: int = 128
    length_sample: int = 5_000
    lengths: tuple = (16, 32, 64, 128, 256, 512)
    seed: int = 20240401


@dataclass
class BenchmarkReport:
    config: BenchmarkConfig
    count_axis: list = field(default_factory=list)
    count_series: dict = field(default_factory=dict)
    length_axis: list = field(default_factory=list)
    length_series: dict = field(default_factory=dict)
    circle_axis: list = field(default_factory=list)
    circle_series: dict = field(default_factory=dict)
    totals_ms: dict = field(default_factory=dict)
    filled: dict = field(default_factory=dict)
    kernel_ms: dict = field(default_factory=dict)
    pixels_per_segment: float = 0.0


class Cancelled(Exception):
    pass


class NullTarget:
    def set_pixel(self, x: int, y: int, intensity: float) -> None:
        pass

    def clear(self) -> None:
        pass


def sun_segments(count: int, max_length: int, seed: int, fixed: bool = False) -> list:
    rnd = random.Random(seed)
    segments = []
    for k in range(count):
        angle = (k % 8) * pi / 4 + rnd.random() * pi / 4
        length = max_length if fixed else rnd.randint(1, max_length)
        c = cos(angle)
        s = sin(angle)
        scale = length / max(abs(c), abs(s))
        segments.append((0, 0, round(c * scale), round(s * scale)))
    return segments


def random_circles(count: int, max_radius: int, spread: int, seed: int) -> list:
    rnd = random.Random(seed)
    return [
        (rnd.randint(-spread, spread), rnd.randint(-spread, spread), rnd.randint(1, max_radius))
        for _ in range(count)
    ]


def _chunk_bounds(total: int, chunks: int) -> list:
    return [total * (i + 1) // chunks for i in range(chunks)]


def _time_segments_cumulative(function, segments, grid, chunks) -> list:
    bounds = _chunk_bounds(len(segments), chunks)
    grid.clear()
    cumulative = []
    spent = 0.0
    start = 0
    for end in bounds:
        part = segments[start:end]
        t0 = perf_counter()
        for x0, y0, x1, y1 in part:
            function(x0, y0, x1, y1, grid)
        spent += perf_counter() - t0
        cumulative.append(spent * 1000.0)
        start = end
    return cumulative


def _time_circles_cumulative(circles, grid, chunks) -> list:
    bounds = _chunk_bounds(len(circles), chunks)
    grid.clear()
    cumulative = []
    spent = 0.0
    start = 0
    for end in bounds:
        part = circles[start:end]
        t0 = perf_counter()
        for cx, cy, r in part:
            bresenham_circle(cx, cy, r, grid)
        spent += perf_counter() - t0
        cumulative.append(spent * 1000.0)
        start = end
    return cumulative


def _time_total(function, segments, grid) -> float:
    grid.clear()
    t0 = perf_counter()
    for x0, y0, x1, y1 in segments:
        function(x0, y0, x1, y1, grid)
    return (perf_counter() - t0) * 1000.0


def _elementwise_min(runs: list) -> list:
    return [min(values) for values in zip(*runs)]


def run_benchmark(
    config: BenchmarkConfig,
    progress: Optional[ProgressCallback] = None,
    cancelled: Optional[CancelCallback] = None,
) -> Optional[BenchmarkReport]:
    names = list(LINE_ALGORITHMS)
    steps_total = (
        2 * len(names) * config.repeats
        + config.repeats
        + len(names) * len(config.lengths) * config.repeats
    )
    state = {"done": 0}

    def tick(message: str) -> None:
        if cancelled is not None and cancelled():
            raise Cancelled
        if progress is not None:
            progress(state["done"] / steps_total, message)
        state["done"] += 1

    half = config.max_length + config.max_radius
    report = BenchmarkReport(config=config)
    segments = sun_segments(config.segments, config.max_length, config.seed)
    circles = random_circles(config.circles, config.max_radius, config.max_radius, config.seed + 1)
    report.pixels_per_segment = sum(max(abs(s[2]), abs(s[3])) + 1 for s in segments) / max(1, len(segments))
    report.count_axis = _chunk_bounds(config.segments, config.chunks)
    report.circle_axis = _chunk_bounds(config.circles, config.chunks)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        grid = VirtualGrid.centered(half)
        for name in names:
            runs = []
            for repeat in range(config.repeats):
                tick(f"{name}: {config.segments} отрезков, прогон {repeat + 1}")
                runs.append(_time_segments_cumulative(LINE_ALGORITHMS[name], segments, grid, config.chunks))
            report.count_series[name] = _elementwise_min(runs)
            report.totals_ms[name] = report.count_series[name][-1]
            report.filled[name] = grid.filled

        null_target = NullTarget()
        for name in names:
            best = None
            for repeat in range(config.repeats):
                tick(f"{name}: без записи в растр, прогон {repeat + 1}")
                elapsed = _time_total(LINE_ALGORITHMS[name], segments, null_target)
                best = elapsed if best is None else min(best, elapsed)
            report.kernel_ms[name] = best

        runs = []
        for repeat in range(config.repeats):
            tick(f"Окружности: {config.circles} шт., прогон {repeat + 1}")
            runs.append(_time_circles_cumulative(circles, grid, config.chunks))
        report.circle_series[CIRCLE_NAME] = _elementwise_min(runs)
        report.totals_ms[CIRCLE_NAME] = report.circle_series[CIRCLE_NAME][-1]
        report.filled[CIRCLE_NAME] = grid.filled

        report.length_axis = list(config.lengths)
        for name in names:
            report.length_series[name] = []
        for length in config.lengths:
            small_grid = VirtualGrid.centered(length)
            sample = sun_segments(config.length_sample, length, config.seed + length, fixed=True)
            for name in names:
                best = None
                for repeat in range(config.repeats):
                    tick(f"{name}: длина {length}, прогон {repeat + 1}")
                    elapsed = _time_total(LINE_ALGORITHMS[name], sample, small_grid)
                    best = elapsed if best is None else min(best, elapsed)
                report.length_series[name].append(best)
    except Cancelled:
        return None
    finally:
        if gc_was_enabled:
            gc.enable()
    if progress is not None:
        progress(1.0, "Готово")
    return report


def format_report(report: BenchmarkReport) -> str:
    config = report.config
    lines = [
        f"Отрезков: {config.segments}, окружностей: {config.circles}, прогонов: {config.repeats} (берётся минимум)",
        f"Средняя длина отрезка: {report.pixels_per_segment:.1f} клеток",
        "",
    ]
    for name, total in report.totals_ms.items():
        lines.append(f"{name}: {total:.1f} мс, закрашено клеток: {report.filled[name]}")
    lines.append("")
    lines.append("Без записи в растр (пустая цель):")
    for name, total in report.kernel_ms.items():
        lines.append(f"{name}: {total:.1f} мс")
    base = report.totals_ms.get("Брезенхем")
    dda = report.totals_ms.get("ЦДА")
    if base and dda:
        lines.append("")
        lines.append(f"ЦДА / Брезенхем с растром = {dda / base:.3f}")
    base = report.kernel_ms.get("Брезенхем")
    dda = report.kernel_ms.get("ЦДА")
    if base and dda:
        lines.append(f"ЦДА / Брезенхем без растра = {dda / base:.3f}")
    return "\n".join(lines)


def save_csv(report: BenchmarkReport, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(["Отрезков"] + list(report.count_series))
        for i, count in enumerate(report.count_axis):
            writer.writerow([count] + [f"{series[i]:.3f}" for series in report.count_series.values()])
        writer.writerow([])
        writer.writerow(["Длина"] + list(report.length_series))
        for i, length in enumerate(report.length_axis):
            writer.writerow([length] + [f"{series[i]:.3f}" for series in report.length_series.values()])
        writer.writerow([])
        writer.writerow(["Алгоритм", "Всего, мс", "Без записи, мс"])
        for name in report.kernel_ms:
            writer.writerow([name, f"{report.totals_ms[name]:.3f}", f"{report.kernel_ms[name]:.3f}"])
        writer.writerow([])
        writer.writerow(["Окружностей"] + list(report.circle_series))
        for i, count in enumerate(report.circle_axis):
            writer.writerow([count] + [f"{series[i]:.3f}" for series in report.circle_series.values()])
