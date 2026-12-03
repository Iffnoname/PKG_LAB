from typing import Iterator


class VirtualGrid:
    def __init__(self, x_min: int, x_max: int, y_min: int, y_max: int) -> None:
        if x_max < x_min or y_max < y_min:
            raise ValueError("invalid grid bounds")
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.width = x_max - x_min + 1
        self.height = y_max - y_min + 1
        self.rows = [bytearray(self.width) for _ in range(self.height)]
        self.filled = 0
        self.writes = 0

    @classmethod
    def centered(cls, half_width: int, half_height: int | None = None) -> "VirtualGrid":
        if half_height is None:
            half_height = half_width
        return cls(-half_width, half_width, -half_height, half_height)

    def set_pixel(self, x: int, y: int, intensity: float) -> None:
        column = x - self.x_min
        row_index = self.y_max - y
        if 0 <= column < self.width and 0 <= row_index < self.height:
            value = int(intensity * 255 + 0.5)
            row = self.rows[row_index]
            old = row[column]
            if value > old:
                row[column] = value
                if old == 0:
                    self.filled += 1
            self.writes += 1

    def get(self, x: int, y: int) -> int:
        column = x - self.x_min
        row_index = self.y_max - y
        if 0 <= column < self.width and 0 <= row_index < self.height:
            return self.rows[row_index][column]
        return 0

    def clear(self) -> None:
        empty = bytes(self.width)
        for row in self.rows:
            row[:] = empty
        self.filled = 0
        self.writes = 0

    def cells(self) -> Iterator[tuple[int, int, int]]:
        for row_index, row in enumerate(self.rows):
            y = self.y_max - row_index
            for column, value in enumerate(row):
                if value:
                    yield self.x_min + column, y, value


class PixelRecorder:
    def __init__(self) -> None:
        self.pixels: list[tuple[int, int, float]] = []

    def set_pixel(self, x: int, y: int, intensity: float) -> None:
        self.pixels.append((x, y, intensity))

    def distinct(self) -> list[tuple[int, int]]:
        seen = []
        marks = set()
        for x, y, _ in self.pixels:
            if (x, y) not in marks:
                marks.add((x, y))
                seen.append((x, y))
        return seen
