from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


@dataclass
class Configuration:
    """One dislocation arrangement read from an LPA-input `.dat` file."""

    name: str
    index: int
    sign: np.ndarray
    x: np.ndarray
    y: np.ndarray
    density: float
    line_dir: np.ndarray
    burgers_dir: np.ndarray
    contrast: float
    a_cell: float
    side: float
    nu: float

    @property
    def n(self):
        return len(self.sign)

    @property
    def area(self):
        return self.side ** 2

    @property
    def burgers_vector(self):
        return self.burgers_dir * self.a_cell / 2.0

    @property
    def b(self):
        return float(np.linalg.norm(self.burgers_vector))

    @property
    def bs(self):
        """Screw component of b (projection on the line direction)."""
        l_hat = self.line_dir / np.linalg.norm(self.line_dir)
        bs = float(np.dot(l_hat, self.burgers_vector))
        return 0.0 if abs(bs) < 1e-9 * self.b else bs

    @property
    def be(self):
        """Edge component of b."""
        be = float(np.sqrt(max(self.b ** 2 - self.bs ** 2, 0.0)))
        return 0.0 if be < 1e-9 * self.b else be

    @property
    def character(self):
        if self.be < 1e-6 * self.b:
            return "screw"
        if abs(self.bs) < 1e-6 * self.b:
            return "edge"
        return "mixed"

    def positions(self, s=None):
        sel = slice(None) if s is None else (self.sign == s)
        return np.column_stack([self.x[sel], self.y[sel]])


def _value(line):
    return line.split("#")[0].split()


def file_index(path):
    """Trailing integer of a file name (`..._17.dat` -> 17)."""
    m = re.search(r"_(\d+)\.dat$", Path(path).name)
    return int(m.group(1)) if m else 0


def read_dat(path):
    path = Path(path)
    lines = path.read_text().splitlines()
    n = int(float(_value(lines[11])[0]))
    rows = np.array([[float(v) for v in lines[i].split()[:3]] for i in range(13, 13 + n)])
    return Configuration(
        name=path.stem,
        index=file_index(path),
        sign=rows[:, 0],
        x=rows[:, 1],
        y=rows[:, 2],
        density=float(_value(lines[1])[0]),
        line_dir=np.array([float(v) for v in _value(lines[2])]),
        burgers_dir=np.array([float(v) for v in _value(lines[4])]),
        contrast=float(_value(lines[6])[0]),
        a_cell=float(_value(lines[7])[0]),
        side=float(_value(lines[8])[0]),
        nu=float(_value(lines[10])[0]),
    )
