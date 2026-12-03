from math import ceil

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from virtual_grid import VirtualGrid

MARGIN_LEFT = 52
MARGIN_RIGHT = 24
MARGIN_TOP = 22
MARGIN_BOTTOM = 34
INVERT = bytes(range(255, -1, -1))
STEPS = (1, 2, 5, 10, 20, 50, 100)


class GridPainter(QWidget):
    hovered = Signal(int, int, int)
    zoom_requested = Signal(int)

    def __init__(self, grid: VirtualGrid, cell: int = 20, parent=None) -> None:
        super().__init__(parent)
        self._grid = grid
        self._cell = cell
        self._buffer = b""
        self._image = None
        self.setMouseTracking(True)
        self.refresh()

    def set_grid(self, grid: VirtualGrid) -> None:
        self._grid = grid
        self.refresh()

    def set_cell(self, cell: int) -> None:
        self._cell = max(2, cell)
        self._resize_to_grid()
        self.update()

    def cell(self) -> int:
        return self._cell

    def refresh(self) -> None:
        grid = self._grid
        stride = (grid.width + 3) // 4 * 4
        padding = bytes(stride - grid.width)
        data = bytearray()
        for row in grid.rows:
            data += row.translate(INVERT)
            data += padding
        self._buffer = bytes(data)
        self._image = QImage(self._buffer, grid.width, grid.height, stride, QImage.Format.Format_Grayscale8)
        self._resize_to_grid()
        self.update()

    def _resize_to_grid(self) -> None:
        self.setFixedSize(
            MARGIN_LEFT + self._grid.width * self._cell + MARGIN_RIGHT,
            MARGIN_TOP + self._grid.height * self._cell + MARGIN_BOTTOM,
        )

    def _label_step(self) -> int:
        need = ceil(30 / self._cell)
        for step in STEPS:
            if step >= need:
                return step
        return STEPS[-1]

    def paintEvent(self, event) -> None:
        grid = self._grid
        cs = self._cell
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(255, 255, 255))
        left = MARGIN_LEFT
        top = MARGIN_TOP
        width = grid.width * cs
        height = grid.height * cs
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.drawImage(QRectF(left, top, width, height), self._image)

        if cs >= 6:
            painter.setPen(QPen(QColor(205, 205, 205), 1))
            for column in range(grid.width + 1):
                x = left + column * cs
                painter.drawLine(QPointF(x, top), QPointF(x, top + height))
            for row in range(grid.height + 1):
                y = top + row * cs
                painter.drawLine(QPointF(left, y), QPointF(left + width, y))
        painter.setPen(QPen(QColor(60, 60, 60), 1))
        painter.drawRect(QRectF(left, top, width, height))

        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)
        step = self._label_step()
        painter.setPen(QPen(QColor(40, 40, 40), 1))
        for x in range(grid.x_min, grid.x_max + 1):
            if x % step == 0:
                cx = left + (x - grid.x_min) * cs + cs / 2
                painter.drawLine(QPointF(cx, top + height), QPointF(cx, top + height + 4))
                painter.drawText(
                    QRectF(cx - 22, top + height + 5, 44, 16), Qt.AlignmentFlag.AlignCenter, str(x)
                )
        for y in range(grid.y_min, grid.y_max + 1):
            if y % step == 0:
                cy = top + (grid.y_max - y) * cs + cs / 2
                painter.drawLine(QPointF(left - 4, cy), QPointF(left, cy))
                painter.drawText(
                    QRectF(left - 48, cy - 8, 42, 16),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    str(y),
                )

        axis_pen = QPen(QColor(200, 40, 40), 2)
        painter.setPen(axis_pen)
        painter.setBrush(QColor(200, 40, 40))
        if grid.x_min <= 0 <= grid.x_max:
            ax = left + (0 - grid.x_min) * cs + cs / 2
            painter.drawLine(QPointF(ax, top + height), QPointF(ax, top - 2))
            painter.drawPolygon(QPolygonF([QPointF(ax, top - 8), QPointF(ax - 4, top), QPointF(ax + 4, top)]))
            painter.drawText(QPointF(ax + 8, top - 6), "Y")
        if grid.y_min <= 0 <= grid.y_max:
            ay = top + (grid.y_max - 0) * cs + cs / 2
            painter.drawLine(QPointF(left, ay), QPointF(left + width + 2, ay))
            painter.drawPolygon(
                QPolygonF(
                    [
                        QPointF(left + width + 8, ay),
                        QPointF(left + width, ay - 4),
                        QPointF(left + width, ay + 4),
                    ]
                )
            )
            painter.drawText(QPointF(left + width + 4, ay + 16), "X")
        painter.end()

    def _cell_at(self, pos):
        column = int((pos.x() - MARGIN_LEFT) // self._cell)
        row = int((pos.y() - MARGIN_TOP) // self._cell)
        if 0 <= column < self._grid.width and 0 <= row < self._grid.height:
            return self._grid.x_min + column, self._grid.y_max - row
        return None

    def mouseMoveEvent(self, event) -> None:
        cell = self._cell_at(event.position())
        if cell is None:
            self.hovered.emit(0, 0, -1)
        else:
            self.hovered.emit(cell[0], cell[1], self._grid.get(cell[0], cell[1]))

    def leaveEvent(self, event) -> None:
        self.hovered.emit(0, 0, -1)

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom_requested.emit(1 if event.angleDelta().y() > 0 else -1)
            event.accept()
        else:
            event.ignore()
