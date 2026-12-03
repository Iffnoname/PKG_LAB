import math
import random
import unittest

from raster_engine import (
    bresenham_circle,
    bresenham_line,
    castle_pitteway_parabola,
    dda_line,
    step_line,
    wu_line,
)
from virtual_grid import PixelRecorder, VirtualGrid

LINE_FUNCTIONS = (step_line, dda_line, bresenham_line)


def collect(function, *args):
    recorder = PixelRecorder()
    function(*args, recorder)
    return recorder.pixels


def all_directions(length):
    for k in range(16):
        angle = k * math.pi / 8 + 0.01
        c, s = math.cos(angle), math.sin(angle)
        m = max(abs(c), abs(s))
        yield round(length * c / m), round(length * s / m)


class LineTests(unittest.TestCase):
    def test_control_segment(self):
        expected = [(0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (5, 2)]
        for function in LINE_FUNCTIONS:
            cells = [(x, y) for x, y, _ in collect(function, 0, 0, 5, 2)]
            self.assertEqual(cells, expected, function.__name__)

    def test_point(self):
        for function in LINE_FUNCTIONS + (wu_line,):
            cells = [(x, y) for x, y, _ in collect(function, 3, -4, 3, -4)]
            self.assertEqual(cells, [(3, -4)])

    def test_endpoints_and_length_in_all_octants(self):
        for function in LINE_FUNCTIONS:
            for length in (1, 2, 7, 40):
                for dx, dy in all_directions(length):
                    cells = [(x, y) for x, y, _ in collect(function, 0, 0, dx, dy)]
                    self.assertEqual(cells[0], (0, 0))
                    self.assertEqual(cells[-1], (dx, dy))
                    self.assertEqual(len(cells), max(abs(dx), abs(dy)) + 1)

    def test_connected_and_close_to_ideal(self):
        rnd = random.Random(1)
        for function in LINE_FUNCTIONS:
            for _ in range(500):
                x0, y0 = rnd.randint(-30, 30), rnd.randint(-30, 30)
                x1, y1 = rnd.randint(-30, 30), rnd.randint(-30, 30)
                cells = [(x, y) for x, y, _ in collect(function, x0, y0, x1, y1)]
                for (ax, ay), (bx, by) in zip(cells, cells[1:]):
                    self.assertLessEqual(max(abs(bx - ax), abs(by - ay)), 1)
                length = math.hypot(x1 - x0, y1 - y0)
                for x, y in cells:
                    if length:
                        distance = abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / length
                        self.assertLessEqual(distance, 0.75 + 1e-9)

    def test_bresenham_matches_ideal_rounding_without_ties(self):
        for dx, dy in all_directions(37):
            cells = [(x, y) for x, y, _ in collect(bresenham_line, 0, 0, dx, dy)]
            reference = [(x, y) for x, y, _ in collect(dda_line, 0, 0, dx, dy)]
            differing = sum(1 for a, b in zip(cells, reference) if a != b)
            self.assertLessEqual(differing, 2)

    def test_reversed_segment_has_same_cell_count(self):
        for dx, dy in all_directions(25):
            forward = collect(bresenham_line, 0, 0, dx, dy)
            backward = collect(bresenham_line, dx, dy, 0, 0)
            self.assertEqual(len(forward), len(backward))


class WuTests(unittest.TestCase):
    def test_control_values(self):
        pixels = {(x, y): round(i, 6) for x, y, i in collect(wu_line, 0, 0, 5, 2)}
        self.assertEqual(pixels[(1, 0)], 0.6)
        self.assertEqual(pixels[(1, 1)], 0.4)
        self.assertEqual(pixels[(0, 0)], 0.5)
        self.assertEqual(pixels[(5, 2)], 0.5)
        self.assertEqual(len(pixels), 10)

    def test_inner_columns_sum_to_one_in_all_octants(self):
        for dx, dy in all_directions(30):
            pixels = collect(wu_line, 0, 0, dx, dy)
            steep = abs(dy) > abs(dx)
            sums = {}
            for x, y, i in pixels:
                key = y if steep else x
                sums[key] = sums.get(key, 0.0) + i
            keys = sorted(sums)
            for key in keys[1:-1]:
                self.assertAlmostEqual(sums[key], 1.0, places=6)

    def test_intensity_range(self):
        for x, y, i in collect(wu_line, -3, 4, 17, -9):
            self.assertTrue(0.0 < i <= 1.0)


class CircleTests(unittest.TestCase):
    def test_control_circle(self):
        recorder = PixelRecorder()
        bresenham_circle(0, 0, 5, recorder)
        self.assertEqual(len(recorder.distinct()), 28)
        for point in [(0, 5), (1, 5), (2, 5), (3, 4)]:
            self.assertIn(point, recorder.distinct())

    def test_symmetry_and_accuracy(self):
        for r in (1, 2, 3, 10, 57, 128):
            recorder = PixelRecorder()
            bresenham_circle(0, 0, r, recorder)
            cells = set(recorder.distinct())
            for x, y in cells:
                self.assertIn((-x, y), cells)
                self.assertIn((x, -y), cells)
                self.assertIn((y, x), cells)
                self.assertLessEqual(abs(math.hypot(x, y) - r), 0.75)

    def test_offset_center(self):
        recorder = PixelRecorder()
        bresenham_circle(7, -3, 9, recorder)
        for x, y in recorder.distinct():
            self.assertLessEqual(abs(math.hypot(x - 7, y + 3) - 9), 0.75)

    def test_zero_radius(self):
        self.assertEqual(collect(bresenham_circle, 2, 2, 0), [(2, 2, 1.0)])


class ParabolaTests(unittest.TestCase):
    def test_control_points(self):
        recorder = PixelRecorder()
        castle_pitteway_parabola(0, 0, 2, 8, recorder)
        cells = set(recorder.distinct())
        for point in [(0, 0), (4, 2), (5, 3), (-5, 3), (8, 8)]:
            self.assertIn(point, cells)

    def test_accuracy_all_orientations(self):
        for p in (1, 2, 5, 13):
            for orientation in ("up", "down", "left", "right"):
                recorder = PixelRecorder()
                castle_pitteway_parabola(0, 0, p, 60, recorder, orientation)
                for x, y, _ in recorder.pixels:
                    self.assertLessEqual(self.error(orientation, x, y, p), 0.75)

    @staticmethod
    def error(orientation, x, y, p):
        if orientation in ("up", "down"):
            u, v = x, abs(y)
        else:
            u, v = y, abs(x)
        ideal_v = u * u / (4 * p)
        ideal_u = math.sqrt(4 * p * v)
        return min(abs(ideal_v - v), abs(abs(u) - ideal_u))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            castle_pitteway_parabola(0, 0, 0, 5, PixelRecorder())
        with self.assertRaises(ValueError):
            castle_pitteway_parabola(0, 0, 1, 5, PixelRecorder(), "sideways")


class GridTests(unittest.TestCase):
    def test_mapping(self):
        grid = VirtualGrid(-2, 3, -1, 4)
        grid.set_pixel(-2, 4, 1.0)
        self.assertEqual(grid.rows[0][0], 255)
        grid.set_pixel(3, -1, 0.5)
        self.assertEqual(grid.rows[5][5], 128)
        self.assertEqual(grid.get(3, -1), 128)

    def test_bounds_and_clear(self):
        grid = VirtualGrid.centered(3)
        grid.set_pixel(10, 10, 1.0)
        self.assertEqual(grid.filled, 0)
        grid.set_pixel(0, 0, 1.0)
        self.assertEqual(grid.filled, 1)
        grid.clear()
        self.assertEqual(grid.filled, 0)
        self.assertEqual(grid.get(0, 0), 0)

    def test_keeps_maximum(self):
        grid = VirtualGrid.centered(2)
        grid.set_pixel(0, 0, 0.8)
        grid.set_pixel(0, 0, 0.3)
        self.assertEqual(grid.get(0, 0), 204)


if __name__ == "__main__":
    unittest.main()
