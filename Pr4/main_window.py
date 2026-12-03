from time import perf_counter

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import explain
from benchmark import BenchmarkConfig, format_report, run_benchmark, save_csv
from chart_widget import LineChart
from grid_painter import GridPainter
from raster_engine import (
    ORIENTATIONS,
    bresenham_circle,
    bresenham_line,
    castle_pitteway_parabola,
    dda_line,
    step_line,
    wu_line,
)
from virtual_grid import VirtualGrid

ORIENTATION_TITLES = {"up": "вверх", "down": "вниз", "left": "влево", "right": "вправо"}

ALGORITHMS = {
    "Пошаговый алгоритм": {
        "run": lambda g, v: step_line(v["x0"], v["y0"], v["x1"], v["y1"], g),
        "explain": lambda v: explain.explain_step(v["x0"], v["y0"], v["x1"], v["y1"]),
        "fields": {"x0": "Начало X", "y0": "Начало Y", "x1": "Конец X", "y1": "Конец Y"},
    },
    "Алгоритм ЦДА": {
        "run": lambda g, v: dda_line(v["x0"], v["y0"], v["x1"], v["y1"], g),
        "explain": lambda v: explain.explain_dda(v["x0"], v["y0"], v["x1"], v["y1"]),
        "fields": {"x0": "Начало X", "y0": "Начало Y", "x1": "Конец X", "y1": "Конец Y"},
    },
    "Брезенхем (отрезок)": {
        "run": lambda g, v: bresenham_line(v["x0"], v["y0"], v["x1"], v["y1"], g),
        "explain": lambda v: explain.explain_bresenham_line(v["x0"], v["y0"], v["x1"], v["y1"]),
        "fields": {"x0": "Начало X", "y0": "Начало Y", "x1": "Конец X", "y1": "Конец Y"},
    },
    "Ву (сглаживание)": {
        "run": lambda g, v: wu_line(v["x0"], v["y0"], v["x1"], v["y1"], g),
        "explain": lambda v: explain.explain_wu(v["x0"], v["y0"], v["x1"], v["y1"]),
        "fields": {"x0": "Начало X", "y0": "Начало Y", "x1": "Конец X", "y1": "Конец Y"},
    },
    "Брезенхем (окружность)": {
        "run": lambda g, v: bresenham_circle(v["x0"], v["y0"], v["r"], g),
        "explain": lambda v: explain.explain_circle(v["x0"], v["y0"], v["r"]),
        "fields": {"x0": "Центр X", "y0": "Центр Y", "r": "Радиус r"},
    },
    "Кастл-Питвей (парабола)": {
        "run": lambda g, v: castle_pitteway_parabola(v["x0"], v["y0"], v["p"], v["h"], g, v["orientation"]),
        "explain": lambda v: explain.explain_parabola(v["x0"], v["y0"], v["p"], v["h"], v["orientation"]),
        "fields": {"x0": "Вершина X", "y0": "Вершина Y", "p": "Параметр p", "h": "Высота h", "orientation": "Ориентация"},
    },
}

DEFAULTS = {"x0": 0, "y0": 0, "x1": 5, "y1": 2, "r": 5, "p": 2, "h": 8}

BINDING_TEXT = (
    "Привязка к сетке: целочисленная точка (x, y) — это центр клетки, "
    "клетка занимает [x − 0,5; x + 0,5] × [y − 0,5; y + 0,5]. "
    "Ось X направлена вправо, ось Y — вверх, начало координат (0, 0) — центр клетки на пересечении красных осей. "
    "Подписи на осях стоят против центров клеток. Ctrl + колесо мыши — масштаб."
)


class BenchmarkWorker(QThread):
    progress = Signal(int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, config: BenchmarkConfig) -> None:
        super().__init__()
        self._config = config
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            report = run_benchmark(
                self._config,
                lambda fraction, message: self.progress.emit(int(fraction * 100), message),
                lambda: self._cancel,
            )
        except Exception as error:
            self.failed.emit(str(error))
            return
        self.done.emit(report)


class RasterTab(QWidget):
    def __init__(self, status_label: QLabel) -> None:
        super().__init__()
        self._status = status_label
        self._half = 25
        self._grid = VirtualGrid.centered(self._half)
        self._painter = GridPainter(self._grid, 18)
        self._painter.hovered.connect(self._on_hover)
        self._painter.zoom_requested.connect(self._on_zoom)

        scroll = QScrollArea()
        scroll.setWidget(self._painter)
        scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scroll.setWidgetResizable(False)

        self._algorithm = QComboBox()
        self._algorithm.addItems(list(ALGORITHMS))
        self._algorithm.currentTextChanged.connect(self._update_fields)

        self._spins = {}
        self._labels = {}
        form = QFormLayout()
        form.addRow("Алгоритм", self._algorithm)
        for key in ("x0", "y0", "x1", "y1", "r", "p", "h"):
            spin = QSpinBox()
            spin.setRange(-500, 500)
            spin.setValue(DEFAULTS[key])
            label = QLabel(key)
            self._spins[key] = spin
            self._labels[key] = label
            form.addRow(label, spin)
        self._orientation = QComboBox()
        for key in ORIENTATIONS:
            self._orientation.addItem(ORIENTATION_TITLES[key], key)
        self._orientation_label = QLabel("Ориентация")
        form.addRow(self._orientation_label, self._orientation)

        self._half_spin = QSpinBox()
        self._half_spin.setRange(5, 150)
        self._half_spin.setValue(self._half)
        self._half_spin.valueChanged.connect(self._on_half_changed)
        form.addRow("Размер области ±", self._half_spin)

        self._zoom = QSlider(Qt.Orientation.Horizontal)
        self._zoom.setRange(2, 60)
        self._zoom.setValue(self._painter.cell())
        self._zoom.valueChanged.connect(self._painter.set_cell)
        form.addRow("Размер клетки", self._zoom)

        self._accumulate = QCheckBox("Накладывать на предыдущие")
        self._accumulate.setChecked(True)

        build = QPushButton("Построить")
        build.clicked.connect(self._build)
        clear = QPushButton("Очистить")
        clear.clicked.connect(self._clear)
        buttons = QHBoxLayout()
        buttons.addWidget(build)
        buttons.addWidget(clear)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setPlaceholderText("Здесь появятся пошаговые вычисления")
        font = self._log.font()
        font.setFamily("Consolas")
        self._log.setFont(font)

        binding = QLabel(BINDING_TEXT)
        binding.setWordWrap(True)

        box = QGroupBox("Параметры")
        box_layout = QVBoxLayout(box)
        box_layout.addLayout(form)
        box_layout.addWidget(self._accumulate)
        box_layout.addLayout(buttons)

        side = QVBoxLayout()
        side.addWidget(box)
        side.addWidget(QLabel("Вычисления"))
        side.addWidget(self._log, 1)
        side_widget = QWidget()
        side_widget.setLayout(side)
        side_widget.setFixedWidth(360)

        right = QVBoxLayout()
        right.addWidget(binding)
        right.addWidget(scroll, 1)

        layout = QHBoxLayout(self)
        layout.addWidget(side_widget)
        layout.addLayout(right, 1)
        self._update_fields(self._algorithm.currentText())

    def _update_fields(self, name: str) -> None:
        fields = ALGORITHMS[name]["fields"]
        for key, spin in self._spins.items():
            visible = key in fields
            spin.setVisible(visible)
            self._labels[key].setVisible(visible)
            if visible:
                self._labels[key].setText(fields[key])
        has_orientation = "orientation" in fields
        self._orientation.setVisible(has_orientation)
        self._orientation_label.setVisible(has_orientation)
        if name.startswith("Кастл"):
            self._spins["p"].setMinimum(1)
            self._spins["h"].setMinimum(0)

    def _values(self) -> dict:
        values = {key: spin.value() for key, spin in self._spins.items()}
        values["orientation"] = self._orientation.currentData()
        return values

    def _build(self) -> None:
        name = self._algorithm.currentText()
        values = self._values()
        if not self._accumulate.isChecked():
            self._grid.clear()
        before = self._grid.filled
        start = perf_counter()
        try:
            ALGORITHMS[name]["run"](self._grid, values)
        except ValueError as error:
            QMessageBox.warning(self, "Ошибка параметров", str(error))
            return
        elapsed = (perf_counter() - start) * 1e6
        self._painter.refresh()
        self._log.setPlainText("\n".join(ALGORITHMS[name]["explain"](values)))
        self._status.setText(
            f"{name}: новых клеток {self._grid.filled - before}, время построения {elapsed:.1f} мкс"
        )

    def _clear(self) -> None:
        self._grid.clear()
        self._painter.refresh()
        self._log.clear()
        self._status.setText("Растр очищен")

    def _on_half_changed(self, value: int) -> None:
        self._half = value
        self._grid = VirtualGrid.centered(value)
        self._painter.set_grid(self._grid)
        self._log.clear()

    def _on_zoom(self, direction: int) -> None:
        self._zoom.setValue(self._zoom.value() + 2 * direction)

    def _on_hover(self, x: int, y: int, value: int) -> None:
        if value < 0:
            return
        self._status.setText(
            f"Клетка ({x}, {y}): центр в точке ({x}; {y}), интенсивность {value / 255:.2f}"
        )


class BenchmarkTab(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._worker = None
        self._report = None

        self._segments = QSpinBox()
        self._segments.setRange(1000, 1_000_000)
        self._segments.setSingleStep(10_000)
        self._segments.setValue(100_000)
        self._circles = QSpinBox()
        self._circles.setRange(1000, 1_000_000)
        self._circles.setSingleStep(10_000)
        self._circles.setValue(50_000)
        self._repeats = QSpinBox()
        self._repeats.setRange(1, 20)
        self._repeats.setValue(5)

        self._start = QPushButton("Запустить")
        self._start.clicked.connect(self._on_start)
        self._cancel = QPushButton("Отмена")
        self._cancel.setEnabled(False)
        self._cancel.clicked.connect(self._on_cancel)
        self._save_csv = QPushButton("Сохранить CSV")
        self._save_csv.setEnabled(False)
        self._save_csv.clicked.connect(self._on_save_csv)
        self._save_png = QPushButton("Сохранить графики")
        self._save_png.setEnabled(False)
        self._save_png.clicked.connect(self._on_save_png)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Отрезков"))
        controls.addWidget(self._segments)
        controls.addWidget(QLabel("Окружностей"))
        controls.addWidget(self._circles)
        controls.addWidget(QLabel("Прогонов"))
        controls.addWidget(self._repeats)
        controls.addWidget(self._start)
        controls.addWidget(self._cancel)
        controls.addWidget(self._save_csv)
        controls.addWidget(self._save_png)
        controls.addStretch(1)

        self._progress = QProgressBar()
        self._message = QLabel("Чистое время заполнения виртуального растра, без отрисовки интерфейса")

        self._chart_count = LineChart()
        self._chart_length = LineChart()
        self._chart_circles = LineChart()
        self._text = QPlainTextEdit()
        self._text.setReadOnly(True)

        charts = QGridLayout()
        charts.addWidget(self._chart_count, 0, 0)
        charts.addWidget(self._chart_length, 0, 1)
        charts.addWidget(self._chart_circles, 1, 0)
        charts.addWidget(self._text, 1, 1)

        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(self._progress)
        layout.addWidget(self._message)
        layout.addLayout(charts, 1)

    def _on_start(self) -> None:
        config = BenchmarkConfig(
            segments=self._segments.value(),
            circles=self._circles.value(),
            repeats=self._repeats.value(),
        )
        self._worker = BenchmarkWorker(config)
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._start.setEnabled(False)
        self._cancel.setEnabled(True)
        self._progress.setValue(0)
        self._text.clear()
        self._worker.start()

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def _on_progress(self, percent: int, message: str) -> None:
        self._progress.setValue(percent)
        self._message.setText(message)

    def _finish(self) -> None:
        self._start.setEnabled(True)
        self._cancel.setEnabled(False)
        if self._worker is not None:
            self._worker.wait()

    def _on_failed(self, message: str) -> None:
        self._finish()
        QMessageBox.critical(self, "Ошибка бенчмарка", message)

    def _on_done(self, report) -> None:
        self._finish()
        if report is None:
            self._message.setText("Остановлено")
            return
        self._report = report
        self._chart_count.set_data(
            "Время от числа отрезков", "Число отрезков", report.count_axis, report.count_series
        )
        self._chart_length.set_data(
            f"Время для {report.config.length_sample} отрезков от длины",
            "Длина отрезка, клеток",
            report.length_axis,
            report.length_series,
        )
        self._chart_circles.set_data(
            "Время от числа окружностей", "Число окружностей", report.circle_axis, report.circle_series
        )
        self._text.setPlainText(format_report(report))
        self._save_csv.setEnabled(True)
        self._save_png.setEnabled(True)
        self._message.setText("Готово")

    def _on_save_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить CSV", "benchmark.csv", "CSV (*.csv)")
        if path and self._report is not None:
            save_csv(self._report, path)

    def _on_save_png(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Папка для графиков")
        if not directory:
            return
        charts = {
            "time_vs_count.png": self._chart_count,
            "time_vs_length.png": self._chart_length,
            "time_circles.png": self._chart_circles,
        }
        for name, chart in charts.items():
            chart.grab().save(f"{directory}/{name}")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Лабораторная работа 4. Базовые растровые алгоритмы")
        self.resize(1360, 820)
        self._status = QLabel("Готово")
        self.statusBar().addWidget(self._status, 1)
        tabs = QTabWidget()
        tabs.addTab(RasterTab(self._status), "Растеризация")
        tabs.addTab(BenchmarkTab(), "Стресс-тест")
        self.setCentralWidget(tabs)

    def closeEvent(self, event) -> None:
        event.accept()
