from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

COLORS = [QColor(31, 119, 180), QColor(214, 39, 40), QColor(44, 160, 44), QColor(148, 103, 189)]


def _format(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"


def _nice_max(value: float) -> float:
    if value <= 0:
        return 1.0
    magnitude = 1.0
    while magnitude * 10 <= value:
        magnitude *= 10
    while magnitude > value:
        magnitude /= 10
    for factor in (1, 2, 2.5, 5, 10):
        if factor * magnitude >= value:
            return factor * magnitude
    return 10 * magnitude


class LineChart(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._title = ""
        self._x_label = ""
        self._y_label = "Время, мс"
        self._xs = []
        self._series = {}
        self.setMinimumSize(360, 260)

    def set_data(self, title: str, x_label: str, xs: list, series: dict) -> None:
        self._title = title
        self._x_label = x_label
        self._xs = list(xs)
        self._series = {name: list(values) for name, values in series.items()}
        self.update()

    def clear(self) -> None:
        self._xs = []
        self._series = {}
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(255, 255, 255))
        font = QFont()
        font.setPointSize(9)
        painter.setFont(font)
        painter.setPen(QColor(30, 30, 30))
        painter.drawText(QRectF(0, 4, self.width(), 18), Qt.AlignmentFlag.AlignCenter, self._title)
        plot = QRectF(60, 34, self.width() - 80, self.height() - 100)
        painter.setPen(QPen(QColor(80, 80, 80), 1))
        painter.drawRect(plot)
        if not self._xs or not self._series:
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "Нет данных")
            painter.end()
            return
        y_max = _nice_max(max(max(values) for values in self._series.values()))
        x_min = min(self._xs)
        x_max = max(self._xs)
        span = (x_max - x_min) or 1

        def map_point(x, y):
            px = plot.left() + (x - x_min) / span * plot.width()
            py = plot.bottom() - y / y_max * plot.height()
            return QPointF(px, py)

        for i in range(6):
            value = y_max * i / 5
            y = plot.bottom() - plot.height() * i / 5
            painter.setPen(QPen(QColor(225, 225, 225), 1))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor(40, 40, 40))
            painter.drawText(
                QRectF(0, y - 8, plot.left() - 6, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                _format(value),
            )
        for x in self._xs:
            px = map_point(x, 0).x()
            painter.setPen(QPen(QColor(235, 235, 235), 1))
            painter.drawLine(QPointF(px, plot.top()), QPointF(px, plot.bottom()))
            painter.setPen(QColor(40, 40, 40))
            painter.drawText(QRectF(px - 28, plot.bottom() + 3, 56, 16), Qt.AlignmentFlag.AlignCenter, _format(x))
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 20, plot.width(), 16), Qt.AlignmentFlag.AlignCenter, self._x_label
        )
        painter.save()
        painter.translate(14, plot.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-60, -8, 120, 16), Qt.AlignmentFlag.AlignCenter, self._y_label)
        painter.restore()

        legend_y = plot.bottom() + 40
        legend_x = plot.left()
        for index, (name, values) in enumerate(self._series.items()):
            color = COLORS[index % len(COLORS)]
            painter.setPen(QPen(color, 2))
            points = [map_point(x, y) for x, y in zip(self._xs, values)]
            painter.drawPolyline(QPolygonF(points))
            painter.setBrush(color)
            for point in points:
                painter.drawEllipse(point, 3, 3)
            painter.drawLine(QPointF(legend_x, legend_y + 8), QPointF(legend_x + 16, legend_y + 8))
            painter.setPen(QColor(30, 30, 30))
            metrics = painter.fontMetrics()
            painter.drawText(QPointF(legend_x + 20, legend_y + 12), name)
            legend_x += 30 + metrics.horizontalAdvance(name)
        painter.end()
