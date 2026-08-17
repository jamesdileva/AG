from __future__ import annotations
import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .gltf_exporter import BONE_HIERARCHY, MECANIM_REQUIRED_15

EDGE_TABLE = [
    0x0, 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c,
    0x80c, 0x905, 0xa0f, 0xb06, 0xc0a, 0xd03, 0xe09, 0xf00,
    0x190, 0x99, 0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c,
    0x99c, 0x895, 0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90,
    0x230, 0x339, 0x33, 0x13a, 0x636, 0x73f, 0x435, 0x53c,
    0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30,
    0x3a0, 0x2a9, 0x1a3, 0xaa, 0x7a6, 0x6af, 0x5a5, 0x4ac,
    0xbac, 0xaa5, 0x9af, 0x8a6, 0xfaa, 0xea3, 0xda9, 0xca0,
    0x460, 0x569, 0x663, 0x76a, 0x66, 0x16f, 0x265, 0x36c,
    0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963, 0xa69, 0xb60,
    0x5f0, 0x4f9, 0x7f3, 0x6fa, 0x1f6, 0xff, 0x3f5, 0x2fc,
    0xdfc, 0xcf5, 0xfff, 0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0,
    0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x55, 0x15c,
    0xe5c, 0xf55, 0xc5f, 0xd56, 0xa5a, 0xb53, 0x859, 0x950,
    0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6, 0x2cf, 0x1c5, 0xcc,
    0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0,
    0x8c0, 0x9c9, 0xac3, 0xbca, 0xcc6, 0xdcf, 0xec5, 0xfcc,
    0xcc, 0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9, 0x7c0,
    0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c,
    0x15c, 0x55, 0x35f, 0x256, 0x55a, 0x453, 0x759, 0x650,
    0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc,
    0x2fc, 0x3f5, 0xff, 0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0,
    0xb60, 0xa69, 0x963, 0x86a, 0xf66, 0xe6f, 0xd65, 0xc6c,
    0x36c, 0x265, 0x16f, 0x66, 0x76a, 0x663, 0x569, 0x460,
    0xca0, 0xda9, 0xea3, 0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac,
    0x4ac, 0x5a5, 0x6af, 0x7a6, 0xaa, 0x1a3, 0x2a9, 0x3a0,
    0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c,
    0x53c, 0x435, 0x73f, 0x636, 0x13a, 0x33, 0x339, 0x230,
    0xe90, 0xf99, 0xc93, 0xd9a, 0xa96, 0xb9f, 0x895, 0x99c,
    0x69c, 0x795, 0x49f, 0x596, 0x29a, 0x393, 0x99, 0x190,
    0xf00, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905, 0x80c,
    0x70c, 0x605, 0x50f, 0x406, 0x30a, 0x203, 0x109, 0x0,
]

TRI_TABLE = [
    [],
    [8, 0, 3],
    [1, 0, 9],
    [8, 1, 3, 8, 9, 1],
    [10, 2, 1],
    [8, 0, 3, 1, 10, 2],
    [9, 2, 0, 9, 10, 2],
    [3, 8, 2, 2, 8, 10, 10, 8, 9],
    [3, 2, 11],
    [0, 2, 8, 2, 11, 8],
    [1, 0, 9, 2, 11, 3],
    [2, 9, 1, 11, 9, 2, 8, 9, 11],
    [3, 10, 11, 3, 1, 10],
    [1, 10, 0, 0, 10, 8, 8, 10, 11],
    [0, 11, 3, 9, 11, 0, 10, 11, 9],
    [8, 9, 11, 11, 9, 10],
    [7, 4, 8],
    [3, 7, 0, 7, 4, 0],
    [7, 4, 8, 9, 1, 0],
    [9, 1, 4, 4, 1, 7, 7, 1, 3],
    [7, 4, 8, 2, 1, 10],
    [4, 3, 7, 4, 0, 3, 2, 1, 10],
    [2, 0, 10, 0, 9, 10, 7, 4, 8],
    [9, 10, 4, 4, 10, 3, 3, 10, 2, 4, 3, 7],
    [4, 8, 7, 3, 2, 11],
    [7, 4, 11, 11, 4, 2, 2, 4, 0],
    [1, 0, 9, 2, 11, 3, 8, 7, 4],
    [2, 11, 1, 1, 11, 9, 9, 11, 7, 9, 7, 4],
    [10, 11, 1, 11, 3, 1, 4, 8, 7],
    [4, 0, 7, 7, 0, 10, 0, 1, 10, 7, 10, 11],
    [7, 4, 8, 0, 11, 3, 9, 11, 0, 10, 11, 9],
    [4, 11, 7, 9, 11, 4, 10, 11, 9],
    [9, 4, 5],
    [9, 4, 5, 0, 3, 8],
    [0, 5, 1, 0, 4, 5],
    [4, 3, 8, 5, 3, 4, 1, 3, 5],
    [5, 9, 4, 10, 2, 1],
    [8, 0, 3, 1, 10, 2, 4, 5, 9],
    [10, 4, 5, 2, 4, 10, 0, 4, 2],
    [3, 10, 2, 8, 10, 3, 5, 10, 8, 4, 5, 8],
    [9, 4, 5, 11, 3, 2],
    [11, 0, 2, 11, 8, 0, 9, 4, 5],
    [5, 1, 4, 1, 0, 4, 11, 3, 2],
    [5, 1, 4, 4, 1, 11, 1, 2, 11, 4, 11, 8],
    [3, 10, 11, 3, 1, 10, 5, 9, 4],
    [9, 4, 5, 1, 10, 0, 0, 10, 8, 8, 10, 11],
    [5, 0, 4, 11, 0, 5, 11, 3, 0, 10, 11, 5],
    [5, 10, 4, 4, 10, 8, 8, 10, 11],
    [9, 7, 5, 9, 8, 7],
    [0, 5, 9, 3, 5, 0, 7, 5, 3],
    [8, 7, 0, 0, 7, 1, 1, 7, 5],
    [7, 5, 3, 3, 5, 1],
    [7, 5, 8, 5, 9, 8, 2, 1, 10],
    [10, 2, 1, 0, 5, 9, 3, 5, 0, 7, 5, 3],
    [8, 2, 0, 5, 2, 8, 10, 2, 5, 7, 5, 8],
    [2, 3, 10, 10, 3, 5, 5, 3, 7],
    [9, 7, 5, 9, 8, 7, 11, 3, 2],
    [0, 2, 9, 9, 2, 7, 7, 2, 11, 9, 7, 5],
    [3, 2, 11, 8, 7, 0, 0, 7, 1, 1, 7, 5],
    [11, 1, 2, 7, 1, 11, 5, 1, 7],
    [3, 1, 11, 11, 1, 10, 8, 7, 9, 9, 7, 5],
    [11, 7, 0, 7, 5, 0, 5, 9, 0, 10, 11, 0, 1, 10, 0],
    [0, 5, 10, 0, 7, 5, 0, 8, 7, 0, 10, 11, 0, 11, 3],
    [10, 11, 5, 11, 7, 5],
    [5, 6, 10],
    [8, 0, 3, 10, 5, 6],
    [0, 9, 1, 5, 6, 10],
    [8, 1, 3, 8, 9, 1, 10, 5, 6],
    [1, 6, 2, 1, 5, 6],
    [6, 2, 5, 2, 1, 5, 8, 0, 3],
    [5, 6, 9, 9, 6, 0, 0, 6, 2],
    [5, 8, 9, 2, 8, 5, 3, 8, 2, 6, 2, 5],
    [3, 2, 11, 10, 5, 6],
    [0, 2, 8, 2, 11, 8, 5, 6, 10],
    [3, 2, 11, 0, 9, 1, 10, 5, 6],
    [5, 6, 10, 2, 9, 1, 11, 9, 2, 8, 9, 11],
    [11, 3, 6, 6, 3, 5, 5, 3, 1],
    [11, 8, 6, 6, 8, 1, 1, 8, 0, 6, 1, 5],
    [5, 0, 9, 6, 0, 5, 3, 0, 6, 11, 3, 6],
    [6, 9, 5, 11, 9, 6, 8, 9, 11],
    [7, 4, 8, 6, 10, 5],
    [3, 7, 0, 7, 4, 0, 10, 5, 6],
    [7, 4, 8, 6, 10, 5, 9, 1, 0],
    [5, 6, 10, 9, 1, 4, 4, 1, 7, 7, 1, 3],
    [1, 6, 2, 1, 5, 6, 7, 4, 8],
    [6, 1, 5, 2, 1, 6, 0, 7, 4, 3, 7, 0],
    [4, 8, 7, 5, 6, 9, 9, 6, 0, 0, 6, 2],
    [2, 3, 9, 3, 7, 9, 7, 4, 9, 6, 2, 9, 5, 6, 9],
    [2, 11, 3, 7, 4, 8, 10, 5, 6],
    [6, 10, 5, 7, 4, 11, 11, 4, 2, 2, 4, 0],
    [1, 0, 9, 8, 7, 4, 3, 2, 11, 5, 6, 10],
    [1, 2, 9, 9, 2, 11, 9, 11, 4, 4, 11, 7, 5, 6, 10],
    [7, 4, 8, 11, 3, 6, 6, 3, 5, 5, 3, 1],
    [11, 0, 1, 11, 4, 0, 11, 7, 4, 11, 1, 5, 11, 5, 6],
    [6, 9, 5, 0, 9, 6, 11, 0, 6, 3, 0, 11, 4, 8, 7],
    [5, 6, 9, 9, 6, 11, 9, 11, 7, 9, 7, 4],
    [4, 10, 9, 4, 6, 10],
    [10, 4, 6, 10, 9, 4, 8, 0, 3],
    [1, 0, 10, 10, 0, 6, 6, 0, 4],
    [8, 1, 3, 6, 1, 8, 6, 10, 1, 4, 6, 8],
    [9, 2, 1, 4, 2, 9, 6, 2, 4],
    [3, 8, 0, 9, 2, 1, 4, 2, 9, 6, 2, 4],
    [0, 4, 2, 2, 4, 6],
    [8, 2, 3, 4, 2, 8, 6, 2, 4],
    [4, 10, 9, 4, 6, 10, 2, 11, 3],
    [11, 8, 2, 2, 8, 0, 6, 10, 4, 4, 10, 9],
    [2, 11, 3, 1, 0, 10, 10, 0, 6, 6, 0, 4],
    [8, 4, 1, 4, 6, 1, 6, 10, 1, 11, 8, 1, 2, 11, 1],
    [3, 1, 11, 11, 1, 4, 1, 9, 4, 11, 4, 6],
    [6, 11, 1, 11, 8, 1, 8, 0, 1, 4, 6, 1, 9, 4, 1],
    [3, 0, 11, 11, 0, 6, 6, 0, 4],
    [4, 11, 8, 4, 6, 11],
    [6, 8, 7, 10, 8, 6, 9, 8, 10],
    [3, 7, 0, 0, 7, 10, 7, 6, 10, 0, 10, 9],
    [1, 6, 10, 0, 6, 1, 7, 6, 0, 8, 7, 0],
    [10, 1, 6, 6, 1, 7, 7, 1, 3],
    [9, 8, 1, 1, 8, 6, 6, 8, 7, 1, 6, 2],
    [9, 7, 6, 9, 3, 7, 9, 0, 3, 9, 6, 2, 9, 2, 1],
    [7, 6, 8, 8, 6, 0, 0, 6, 2],
    [3, 6, 2, 3, 7, 6],
    [3, 2, 11, 6, 8, 7, 10, 8, 6, 9, 8, 10],
    [7, 9, 0, 7, 10, 9, 7, 6, 10, 7, 0, 2, 7, 2, 11],
    [0, 10, 1, 6, 10, 0, 8, 6, 0, 7, 6, 8, 2, 11, 3],
    [1, 6, 10, 7, 6, 1, 11, 7, 1, 2, 11, 1],
    [1, 9, 6, 9, 8, 6, 8, 7, 6, 3, 1, 6, 11, 3, 6],
    [9, 0, 1, 11, 7, 6],
    [0, 11, 3, 6, 11, 0, 7, 6, 0, 8, 7, 0],
    [7, 6, 11],
    [11, 6, 7],
    [3, 8, 0, 11, 6, 7],
    [1, 0, 9, 6, 7, 11],
    [1, 3, 9, 3, 8, 9, 6, 7, 11],
    [10, 2, 1, 6, 7, 11],
    [10, 2, 1, 3, 8, 0, 6, 7, 11],
    [9, 2, 0, 9, 10, 2, 11, 6, 7],
    [11, 6, 7, 3, 8, 2, 2, 8, 10, 10, 8, 9],
    [2, 6, 3, 6, 7, 3],
    [8, 6, 7, 0, 6, 8, 2, 6, 0],
    [7, 2, 6, 7, 3, 2, 1, 0, 9],
    [8, 9, 7, 7, 9, 2, 2, 9, 1, 7, 2, 6],
    [6, 1, 10, 7, 1, 6, 3, 1, 7],
    [8, 0, 7, 7, 0, 6, 6, 0, 1, 6, 1, 10],
    [7, 3, 6, 6, 3, 9, 3, 0, 9, 6, 9, 10],
    [7, 8, 6, 6, 8, 10, 10, 8, 9],
    [8, 11, 4, 11, 6, 4],
    [11, 0, 3, 6, 0, 11, 4, 0, 6],
    [6, 4, 11, 4, 8, 11, 1, 0, 9],
    [1, 3, 9, 9, 3, 6, 3, 11, 6, 9, 6, 4],
    [8, 11, 4, 11, 6, 4, 1, 10, 2],
    [1, 10, 2, 11, 0, 3, 6, 0, 11, 4, 0, 6],
    [2, 9, 10, 0, 9, 2, 4, 11, 6, 8, 11, 4],
    [3, 4, 9, 3, 6, 4, 3, 11, 6, 3, 9, 10, 3, 10, 2],
    [3, 2, 8, 8, 2, 4, 4, 2, 6],
    [2, 4, 0, 6, 4, 2],
    [0, 9, 1, 3, 2, 8, 8, 2, 4, 4, 2, 6],
    [1, 2, 9, 9, 2, 4, 4, 2, 6],
    [10, 3, 1, 4, 3, 10, 4, 8, 3, 6, 4, 10],
    [10, 0, 1, 6, 0, 10, 4, 0, 6],
    [3, 10, 6, 3, 9, 10, 3, 0, 9, 3, 6, 4, 3, 4, 8],
    [9, 10, 4, 10, 6, 4],
    [9, 4, 5, 7, 11, 6],
    [9, 4, 5, 7, 11, 6, 0, 3, 8],
    [0, 5, 1, 0, 4, 5, 6, 7, 11],
    [11, 6, 7, 4, 3, 8, 5, 3, 4, 1, 3, 5],
    [1, 10, 2, 9, 4, 5, 6, 7, 11],
    [8, 0, 3, 4, 5, 9, 10, 2, 1, 11, 6, 7],
    [7, 11, 6, 10, 4, 5, 2, 4, 10, 0, 4, 2],
    [8, 2, 3, 10, 2, 8, 4, 10, 8, 5, 10, 4, 11, 6, 7],
    [2, 6, 3, 6, 7, 3, 9, 4, 5],
    [5, 9, 4, 8, 6, 7, 0, 6, 8, 2, 6, 0],
    [7, 3, 6, 6, 3, 2, 4, 5, 0, 0, 5, 1],
    [8, 1, 2, 8, 5, 1, 8, 4, 5, 8, 2, 6, 8, 6, 7],
    [9, 4, 5, 6, 1, 10, 7, 1, 6, 3, 1, 7],
    [7, 8, 6, 6, 8, 0, 6, 0, 10, 10, 0, 1, 5, 9, 4],
    [3, 0, 10, 0, 4, 10, 4, 5, 10, 7, 3, 10, 6, 7, 10],
    [8, 6, 7, 10, 6, 8, 5, 10, 8, 4, 5, 8],
    [5, 9, 6, 6, 9, 11, 11, 9, 8],
    [11, 6, 3, 3, 6, 0, 0, 6, 5, 0, 5, 9],
    [8, 11, 0, 0, 11, 5, 5, 11, 6, 0, 5, 1],
    [6, 3, 11, 5, 3, 6, 1, 3, 5],
    [10, 2, 1, 5, 9, 6, 6, 9, 11, 11, 9, 8],
    [3, 11, 0, 0, 11, 6, 0, 6, 9, 9, 6, 5, 1, 10, 2],
    [0, 8, 5, 8, 11, 5, 11, 6, 5, 2, 0, 5, 10, 2, 5],
    [11, 6, 3, 3, 6, 5, 3, 5, 10, 3, 10, 2],
    [3, 9, 8, 6, 9, 3, 5, 9, 6, 2, 6, 3],
    [9, 6, 5, 0, 6, 9, 2, 6, 0],
    [6, 5, 8, 5, 1, 8, 1, 0, 8, 2, 6, 8, 3, 2, 8],
    [2, 6, 1, 6, 5, 1],
    [6, 8, 3, 6, 9, 8, 6, 5, 9, 6, 3, 1, 6, 1, 10],
    [1, 10, 0, 0, 10, 6, 0, 6, 5, 0, 5, 9],
    [3, 0, 8, 6, 5, 10],
    [10, 6, 5],
    [5, 11, 10, 5, 7, 11],
    [5, 11, 10, 5, 7, 11, 3, 8, 0],
    [11, 10, 7, 10, 5, 7, 0, 9, 1],
    [5, 7, 10, 10, 7, 11, 9, 1, 8, 8, 1, 3],
    [2, 1, 11, 11, 1, 7, 7, 1, 5],
    [3, 8, 0, 2, 1, 11, 11, 1, 7, 7, 1, 5],
    [2, 0, 11, 11, 0, 5, 5, 0, 9, 11, 5, 7],
    [2, 9, 5, 2, 8, 9, 2, 3, 8, 2, 5, 7, 2, 7, 11],
    [10, 3, 2, 5, 3, 10, 7, 3, 5],
    [10, 0, 2, 7, 0, 10, 8, 0, 7, 5, 7, 10],
    [0, 9, 1, 10, 3, 2, 5, 3, 10, 7, 3, 5],
    [7, 8, 2, 8, 9, 2, 9, 1, 2, 5, 7, 2, 10, 5, 2],
    [3, 1, 7, 7, 1, 5],
    [0, 7, 8, 1, 7, 0, 5, 7, 1],
    [9, 5, 0, 0, 5, 3, 3, 5, 7],
    [5, 7, 9, 7, 8, 9],
    [4, 10, 5, 8, 10, 4, 11, 10, 8],
    [3, 4, 0, 10, 4, 3, 10, 5, 4, 11, 10, 3],
    [1, 0, 9, 4, 10, 5, 8, 10, 4, 11, 10, 8],
    [4, 3, 11, 4, 1, 3, 4, 9, 1, 4, 11, 10, 4, 10, 5],
    [1, 5, 2, 2, 5, 8, 5, 4, 8, 2, 8, 11],
    [5, 4, 11, 4, 0, 11, 0, 3, 11, 1, 5, 11, 2, 1, 11],
    [5, 11, 2, 5, 8, 11, 5, 4, 8, 5, 2, 0, 5, 0, 9],
    [5, 4, 9, 2, 3, 11],
    [3, 4, 8, 2, 4, 3, 5, 4, 2, 10, 5, 2],
    [5, 4, 10, 10, 4, 2, 2, 4, 0],
    [2, 8, 3, 4, 8, 2, 10, 4, 2, 5, 4, 10, 0, 9, 1],
    [4, 10, 5, 2, 10, 4, 1, 2, 4, 9, 1, 4],
    [8, 3, 4, 4, 3, 5, 5, 3, 1],
    [1, 5, 0, 5, 4, 0],
    [5, 0, 9, 3, 0, 5, 8, 3, 5, 4, 8, 5],
    [5, 4, 9],
    [7, 11, 4, 4, 11, 9, 9, 11, 10],
    [8, 0, 3, 7, 11, 4, 4, 11, 9, 9, 11, 10],
    [0, 4, 1, 1, 4, 11, 4, 7, 11, 1, 11, 10],
    [10, 1, 4, 1, 3, 4, 3, 8, 4, 11, 10, 4, 7, 11, 4],
    [9, 4, 1, 1, 4, 2, 2, 4, 7, 2, 7, 11],
    [1, 9, 2, 2, 9, 4, 2, 4, 11, 11, 4, 7, 3, 8, 0],
    [11, 4, 7, 2, 4, 11, 0, 4, 2],
    [7, 11, 4, 4, 11, 2, 4, 2, 3, 4, 3, 8],
    [10, 9, 2, 2, 9, 7, 7, 9, 4, 2, 7, 3],
    [2, 10, 7, 10, 9, 7, 9, 4, 7, 0, 2, 7, 8, 0, 7],
    [10, 4, 7, 10, 0, 4, 10, 1, 0, 10, 7, 3, 10, 3, 2],
    [8, 4, 7, 10, 1, 2],
    [4, 1, 9, 7, 1, 4, 3, 1, 7],
    [8, 0, 7, 7, 0, 1, 7, 1, 9, 7, 9, 4],
    [0, 7, 3, 0, 4, 7],
    [8, 4, 7],
    [9, 8, 10, 10, 8, 11],
    [3, 11, 0, 0, 11, 9, 9, 11, 10],
    [0, 10, 1, 8, 10, 0, 11, 10, 8],
    [11, 10, 3, 10, 1, 3],
    [1, 9, 2, 2, 9, 11, 11, 9, 8],
    [9, 2, 1, 11, 2, 9, 3, 11, 9, 0, 3, 9],
    [8, 2, 0, 8, 11, 2],
    [11, 2, 3],
    [2, 8, 3, 10, 8, 2, 9, 8, 10],
    [0, 2, 9, 2, 10, 9],
    [3, 2, 8, 8, 2, 10, 8, 10, 1, 8, 1, 0],
    [1, 2, 10],
    [3, 1, 8, 1, 9, 8],
    [9, 0, 1],
    [3, 0, 8],
    [],
]


def _bone_segments(
    skeleton: dict[str, tuple[float, float, float]],
    base_radius: float = 0.12,
    min_radius: float = 0.06,
    radii: dict[str, float] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Build capsule segments parent->child. If `radii` is provided it maps a
    child bone id to an explicit radius (from mesh_builder.radii_for), otherwise
    the length-based heuristic is used."""
    segments: list[tuple[np.ndarray, np.ndarray, float]] = []
    radii = radii or {}
    for child, parent in BONE_HIERARCHY:
        if parent is None:
            continue
        if child not in skeleton or parent not in skeleton:
            continue
        a = np.array(skeleton[parent], dtype=float)
        b = np.array(skeleton[child], dtype=float)
        length = np.linalg.norm(b - a)
        if length < 1e-8:
            continue
        radius = radii.get(child, max(length * 0.3, min_radius))
        segments.append((a, b, radius))
    return segments


def _bone_point_sdf(
    point: np.ndarray,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    radius: float,
) -> float:
    ab = seg_b - seg_a
    ab_len = np.linalg.norm(ab)
    if ab_len < 1e-10:
        return float(np.linalg.norm(point - seg_a)) - radius
    ap = point - seg_a
    t = np.dot(ap, ab) / (ab_len * ab_len)
    t = max(0.0, min(1.0, t))
    closest = seg_a + t * ab
    dist = np.linalg.norm(point - closest)
    return float(dist - radius)


def eval_sdf(
    point: np.ndarray,
    segments: list[tuple[np.ndarray, np.ndarray, float]],
    smooth_k: float = 8.0,
    joints: list[tuple[np.ndarray, float]] | None = None,
) -> float:
    vals = [_bone_point_sdf(point, a, b, r) for a, b, r in segments]
    if joints:
        for c, r in joints:
            vals.append(float(np.linalg.norm(point - c)) - r)
    min_val = min(vals)
    if min_val > 0:
        return min_val
    exp_sum = sum(math.exp(-smooth_k * v) for v in vals)
    if exp_sum < 1e-30:
        return min_val
    return -math.log(exp_sum) / smooth_k


def _marching_cubes(
    sdf_func,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    res: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = res
    xs = np.linspace(bounds_min[0], bounds_max[0], n)
    ys = np.linspace(bounds_min[1], bounds_max[1], n)
    zs = np.linspace(bounds_min[2], bounds_max[2], n)

    grid = np.zeros((n, n, n), dtype=float)
    for iz in range(n):
        for iy in range(n):
            for ix in range(n):
                grid[iz, iy, ix] = sdf_func(np.array([xs[ix], ys[iy], zs[iz]]))

    verts: list[np.ndarray] = []
    faces: list[tuple[int, int, int]] = []

    edge_verts: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = {}

    for iz in range(n - 1):
        for iy in range(n - 1):
            for ix in range(n - 1):
                corners = [
                    (ix, iy, iz),
                    (ix + 1, iy, iz),
                    (ix + 1, iy + 1, iz),
                    (ix, iy + 1, iz),
                    (ix, iy, iz + 1),
                    (ix + 1, iy, iz + 1),
                    (ix + 1, iy + 1, iz + 1),
                    (ix, iy + 1, iz + 1),
                ]
                vals = [grid[cz][cy][cx] for cx, cy, cz in corners]
                cube_code = 0
                for ci in range(8):
                    if vals[ci] < 0:
                        cube_code |= 1 << ci

                if cube_code == 0 or cube_code == 255:
                    continue

                edges = EDGE_TABLE[cube_code]
                tri_indices = TRI_TABLE[cube_code]
                if not tri_indices:
                    continue

                for ei in range(0, len(tri_indices), 3):
                    tri = []
                    for edge_idx_offset in range(3):
                        edge_idx = tri_indices[ei + edge_idx_offset]
                        e0, e1 = EDGE_CONNECTIONS[edge_idx]
                        c0 = corners[e0]
                        c1 = corners[e1]
                        key = tuple(sorted((c0, c1)))
                        if key not in edge_verts:
                            p0 = np.array([xs[c0[0]], ys[c0[1]], zs[c0[2]]])
                            p1 = np.array([xs[c1[0]], ys[c1[1]], zs[c1[2]]])
                            v0 = vals[e0]
                            v1 = vals[e1]
                            if abs(v1 - v0) < 1e-12:
                                t = 0.5
                            else:
                                t = -v0 / (v1 - v0)
                            pt = p0 + t * (p1 - p0)
                            edge_verts[key] = len(verts)
                            verts.append(pt)
                        tri.append(edge_verts[key])
                    if len(tri) == 3:
                        faces.append((tri[0], tri[1], tri[2]))

    return np.array(verts, dtype=float), np.array(faces, dtype=int)


EDGE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def _compute_normals(
    verts: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    norms = np.zeros_like(verts)
    for i in range(faces.shape[0]):
        f = faces[i]
        v0 = verts[f[0]]
        v1 = verts[f[1]]
        v2 = verts[f[2]]
        n = np.cross(v1 - v0, v2 - v0)
        n_len = np.linalg.norm(n)
        if n_len > 1e-10:
            n /= n_len
        norms[f[0]] += n
        norms[f[1]] += n
        norms[f[2]] += n
    norms_len = np.linalg.norm(norms, axis=1, keepdims=True)
    norms_len[norms_len < 1e-10] = 1.0
    norms /= norms_len
    return norms


def _auto_skin_simple(
    verts: np.ndarray,
    skeleton: dict[str, tuple[float, float, float]],
) -> tuple[list[int], list[float]]:
    # Use the FULL BONE_HIERARCHY order (not just bones present in `skeleton`)
    # so joint indices align with the viewer's skin joint list, which is also
    # built by iterating BONE_HIERARCHY. Bones absent from `skeleton` get a far
    # sentinel position so they are never chosen as a nearest bone.
    bone_names = [b for b, _ in BONE_HIERARCHY]
    positions: list[list[float]] = []
    for b in bone_names:
        if b in skeleton:
            positions.append(list(skeleton[b]))
        else:
            positions.append([1e6, 1e6, 1e6])
    bone_positions = np.array(positions, dtype=float)
    tree = cKDTree(bone_positions)

    joints: list[int] = []
    weights: list[float] = []

    for vi in range(verts.shape[0]):
        dists, idxs = tree.query(verts[vi], k=4)
        total_w = 0.0
        local_j = []
        local_w = []
        for ki, di in enumerate(dists):
            if di < 1e-8:
                local_j = [int(idxs[0]), 0, 0, 0]
                local_w = [1.0, 0.0, 0.0, 0.0]
                total_w = 1.0
                break
            w = 1.0 / (di * di)
            local_j.append(int(idxs[ki]))
            local_w.append(w)
            total_w += w
        if total_w > 0:
            local_w = [w / total_w for w in local_w]
        while len(local_j) < 4:
            local_j.append(0)
        while len(local_w) < 4:
            local_w.append(0.0)
        joints.extend(local_j[:4])
        weights.extend(local_w[:4])

    return joints, weights


def _compute_face_quadrics(
    verts: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    n_faces = faces.shape[0]
    quadrics = np.zeros((n_faces, 4, 4), dtype=np.float64)
    for i in range(n_faces):
        i0, i1, i2 = faces[i]
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        n = np.cross(v1 - v0, v2 - v0)
        n_len = np.linalg.norm(n)
        if n_len < 1e-10:
            continue
        n = n / n_len
        d = -float(np.dot(n, v0))
        plane = np.array([n[0], n[1], n[2], d], dtype=np.float64)
        quadrics[i] = np.outer(plane, plane)
    return quadrics


def _compute_vertex_qem(
    n_verts: int,
    faces: np.ndarray,
    face_quadrics: np.ndarray,
) -> np.ndarray:
    qem = np.zeros((n_verts, 4, 4), dtype=np.float64)
    for i in range(faces.shape[0]):
        i0, i1, i2 = faces[i]
        q = face_quadrics[i]
        qem[i0] += q
        qem[i1] += q
        qem[i2] += q
    return qem


def _decimate_vertex_clustering(
    verts: np.ndarray,
    faces: np.ndarray,
    target_tris: int = 5000,
) -> tuple[np.ndarray, np.ndarray]:
    n_faces = faces.shape[0]
    if n_faces <= target_tris:
        return verts, faces

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    bsize = bmax - bmin
    bsize = np.where(bsize < 1e-8, 1.0, bsize)

    voxel_scale = (n_faces / target_tris) ** (1.0 / 3.0)
    voxel_scale = max(1.0, min(voxel_scale, 10.0))
    n_cells = max(1, int(round(32.0 / voxel_scale)))
    cell_size = bsize / n_cells

    cell_ids = np.floor((verts - bmin) / np.where(cell_size < 1e-8, 1.0, cell_size)).astype(np.int32)
    max_id = 2 ** 20
    cell_keys = (
        cell_ids[:, 0].clip(0, max_id - 1).astype(np.int64) * max_id * max_id
        + cell_ids[:, 1].clip(0, max_id - 1).astype(np.int64) * max_id
        + cell_ids[:, 2].clip(0, max_id - 1).astype(np.int64)
    )

    unique_keys, inverse, counts = np.unique(cell_keys, return_inverse=True, return_counts=True)

    face_quadrics = _compute_face_quadrics(verts, faces)
    vertex_qem = _compute_vertex_qem(verts.shape[0], faces, face_quadrics)

    new_verts = np.zeros((len(unique_keys), 3), dtype=verts.dtype)
    for cell_idx in range(len(unique_keys)):
        mask = inverse == cell_idx
        cell_verts = verts[mask]
        cell_q = vertex_qem[mask].sum(axis=0)
        A = cell_q[:3, :3]
        b = cell_q[:3, 3]
        try:
            optimal = np.linalg.solve(A, -b)
            if np.all(np.isfinite(optimal)):
                new_verts[cell_idx] = optimal.astype(verts.dtype)
                continue
        except np.linalg.LinAlgError:
            pass
        new_verts[cell_idx] = cell_verts.mean(axis=0).astype(verts.dtype)

    old_to_new = inverse
    new_faces_list: list[np.ndarray] = []
    for tri in faces:
        n0, n1, n2 = int(old_to_new[tri[0]]), int(old_to_new[tri[1]]), int(old_to_new[tri[2]])
        if n0 == n1 or n1 == n2 or n0 == n2:
            continue
        new_faces_list.append(np.array([n0, n1, n2], dtype=np.int32))

    if len(new_faces_list) < 1:
        return verts, faces

    new_faces = np.stack(new_faces_list)
    new_verts, new_faces = _repair_topology(new_verts, new_faces)
    return new_verts, new_faces


def _repair_topology(
    verts: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if faces.shape[0] == 0:
        return verts, faces

    tri_verts = verts[faces]
    v0 = tri_verts[:, 0, :]
    v1 = tri_verts[:, 1, :]
    v2 = tri_verts[:, 2, :]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.sqrt((cross * cross).sum(axis=1))
    area_threshold = areas.max() * 1e-6 if areas.max() > 0 else 0.0
    valid_idx = np.where(areas > area_threshold)[0]
    if len(valid_idx) < faces.shape[0]:
        faces = faces[valid_idx]
    if faces.shape[0] == 0:
        return verts, faces

    face_sets: set[tuple[int, int, int]] = set()
    unique_face_list: list[np.ndarray] = []
    for tri in faces:
        key = tuple(sorted(int(t) for t in tri))
        if key not in face_sets:
            face_sets.add(key)
            unique_face_list.append(tri)
    faces = np.stack(unique_face_list) if unique_face_list else np.empty((0, 3), dtype=faces.dtype)

    if faces.shape[0] == 0:
        return verts, faces

    used = np.zeros(verts.shape[0], dtype=bool)
    for tri in faces:
        used[tri] = True
    old_to_new = np.full(verts.shape[0], -1, dtype=np.int32)
    new_indices = np.where(used)[0]
    old_to_new[new_indices] = np.arange(len(new_indices))
    verts = verts[new_indices]
    new_faces = old_to_new[faces]
    return verts, new_faces


def build_implicit_mesh(
    skeleton: dict[str, tuple[float, float, float]],
    grid_resolution: int = 48,
    radius_ratio: float = 0.12,
    smooth_k: float = 8.0,
    target_tris: int = 5000,
    radii: dict[str, float] | None = None,
) -> dict[str, Any] | None:
    base_radius = radius_ratio
    segments = _bone_segments(skeleton, base_radius=base_radius, radii=radii)
    if not segments:
        return None

    all_pos = np.array(list(skeleton.values()), dtype=float)
    margin = max(base_radius * 2.0, max((r for _, _, r in segments), default=0.0) * 2.0)
    bounds_min = all_pos.min(axis=0) - margin
    bounds_max = all_pos.max(axis=0) + margin

    # Joint spheres: close the open ends of terminal capsules and round the
    # joints so the union forms a single watertight blob.
    joint_radii: dict[tuple[float, float, float], float] = {}
    for a, b, r in segments:
        ka = (float(a[0]), float(a[1]), float(a[2]))
        kb = (float(b[0]), float(b[1]), float(b[2]))
        joint_radii[ka] = max(joint_radii.get(ka, 0.0), r)
        joint_radii[kb] = max(joint_radii.get(kb, 0.0), r)
    joints = [(np.array(c, dtype=float), r) for c, r in joint_radii.items()]

    def sdf_func(p: np.ndarray) -> float:
        return eval_sdf(p, segments, smooth_k, joints=joints)

    verts, faces = _marching_cubes(sdf_func, bounds_min, bounds_max, grid_resolution)

    if verts.shape[0] < 3 or faces.shape[0] < 1:
        return None

    verts, faces = _decimate_vertex_clustering(verts, faces, target_tris)

    if verts.shape[0] < 3 or faces.shape[0] < 1:
        return None

    norms = _compute_normals(verts, faces)
    joints_list, weights_list = _auto_skin_simple(verts, skeleton)

    return {
        "positions": verts.flatten().tolist(),
        "normals": norms.flatten().tolist(),
        "indices": faces.flatten().tolist(),
        "joints": joints_list,
        "weights": weights_list,
        "num_verts": verts.shape[0],
        "num_faces": faces.shape[0],
    }
