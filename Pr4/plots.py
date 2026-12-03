import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark import BenchmarkReport

MARKERS = ["o", "s", "^", "D"]


def _draw(path, title, x_label, xs, series):
    figure, axis = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for index, (name, values) in enumerate(series.items()):
        axis.plot(xs, values, marker=MARKERS[index % len(MARKERS)], linewidth=1.8, label=name)
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel("Время, мс")
    axis.grid(True, alpha=0.35)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def save_charts(report: BenchmarkReport, directory: str) -> list:
    os.makedirs(directory, exist_ok=True)
    paths = [
        os.path.join(directory, "time_vs_count.png"),
        os.path.join(directory, "time_vs_length.png"),
        os.path.join(directory, "time_circles.png"),
    ]
    _draw(paths[0], "Суммарное время от числа отрезков", "Число отрезков", report.count_axis, report.count_series)
    _draw(
        paths[1],
        f"Время обработки {report.config.length_sample} отрезков от длины",
        "Длина отрезка, клеток",
        report.length_axis,
        report.length_series,
    )
    _draw(paths[2], "Суммарное время от числа окружностей", "Число окружностей", report.circle_axis, report.circle_series)
    return paths
