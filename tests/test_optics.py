import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from solar_heater import optics


def test_reflect_vertical():
    d = np.array([[0.0, 0.0, -1.0]])
    n = np.array([[0.0, 0.0, 1.0]])
    r = optics.reflect(d, n)
    assert np.allclose(r, [[0.0, 0.0, 1.0]])


def test_reflect_45deg():
    d = np.array([[1.0, 0.0, -1.0]]) / np.sqrt(2)
    n = np.array([[0.0, 0.0, 1.0]])
    r = optics.reflect(d, n)
    assert np.allclose(r, np.array([[1.0, 0.0, 1.0]]) / np.sqrt(2))


def test_cylinder_hit_head_on():
    # ray along -z aimed at a cylinder of radius 0.5 centred at x=0, z=0
    o = np.array([[0.0, 1.0, 10.0]])
    d = np.array([[0.0, 0.0, -1.0]])
    t = optics.intersect_cylinders(o, d, np.array([0.0]), 0.0, 0.5, 0.0, 2.0)
    assert np.isclose(t[0, 0], 9.5)


def test_cylinder_miss_lateral():
    o = np.array([[1.0, 1.0, 10.0]])  # offset x beyond radius
    d = np.array([[0.0, 0.0, -1.0]])
    t = optics.intersect_cylinders(o, d, np.array([0.0]), 0.0, 0.5, 0.0, 2.0)
    assert np.isinf(t[0, 0])


def test_cylinder_y_clipping():
    # aimed at the cylinder but outside its axial extent
    o = np.array([[0.0, 5.0, 10.0]])
    d = np.array([[0.0, 0.0, -1.0]])
    t = optics.intersect_cylinders(o, d, np.array([0.0]), 0.0, 0.5, 0.0, 2.0)
    assert np.isinf(t[0, 0])


def test_cylinder_normal():
    p = np.array([[0.5, 1.0, 0.0]])
    n = optics.cylinder_normals(p, np.array([0.0]), 0.0)
    assert np.allclose(n, [[1.0, 0.0, 0.0]])


def test_rectangle_hit_and_miss():
    centers = np.array([[0.0, 1.0, 0.0]])
    u = np.array([[1.0, 0.0, 0.0]])
    v = np.array([[0.0, 1.0, 0.0]])
    n = np.array([[0.0, 0.0, 1.0]])
    d = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    o = np.array([[0.04, 1.0, 1.0],     # inside half-width 0.05
                  [0.06, 1.0, 1.0]])    # outside
    t = optics.intersect_rectangles(o, d, centers, u, v, n, 0.05, 2.0)
    assert np.isclose(t[0, 0], 1.0)
    assert np.isinf(t[1, 0])


def test_tilted_rectangle():
    # mirror tilted 45 deg about y; ray along -x at z=0.1 hits it
    tilt = np.pi / 4
    centers = np.array([[0.0, 1.0, 0.0]])
    u = np.array([[np.cos(tilt), 0.0, np.sin(tilt)]])
    v = np.array([[0.0, 1.0, 0.0]])
    n = np.array([[-np.sin(tilt), 0.0, np.cos(tilt)]])
    o = np.array([[1.0, 1.0, 0.1]])
    d = np.array([[-1.0, 0.0, 0.0]])
    t = optics.intersect_rectangles(o, d, centers, u, v, n, 0.5, 2.0)
    # plane: -sin(t)x + cos(t)z = 0 -> hit at x = z = 0.1 -> t = 0.9
    assert np.isclose(t[0, 0], 0.9)
