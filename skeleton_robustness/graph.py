"""The 25-joint Kinect v2 skeleton of NTU RGB+D as a graph."""

import numpy as np

NUM_JOINTS = 25
CENTER = 20  # joint 21, spine at shoulder height

# (child, parent) pairs, 1-indexed as in the NTU documentation, pointing towards the centre joint
INWARD_1 = [(1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6), (8, 7), (9, 21), (10, 9), (11, 10),
            (12, 11), (13, 1), (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18), (20, 19), (22, 23),
            (23, 8), (24, 25), (25, 12)]
INWARD = [(i - 1, j - 1) for i, j in INWARD_1]
OUTWARD = [(j, i) for i, j in INWARD]

# parent of every joint, used for the bone features; the centre joint is its own parent (zero bone)
PARENT = np.arange(NUM_JOINTS)
for child, parent in INWARD:
    PARENT[child] = parent

# body parts for the occlusion test, 0-indexed
PARTS = {
    "left arm": [4, 5, 6, 7, 21, 22],
    "right arm": [8, 9, 10, 11, 23, 24],
    "legs": list(range(12, 20)),
    "torso and head": [0, 1, 2, 3, 20],
}

ACTIONS = [
    "drink water", "eat meal", "brush teeth", "brush hair", "drop", "pick up", "throw", "sit down", "stand up",
    "clapping", "reading", "writing", "tear up paper", "put on jacket", "take off jacket", "put on a shoe",
    "take off a shoe", "put on glasses", "take off glasses", "put on a hat", "take off a hat", "cheer up",
    "hand waving", "kick something", "reach into pocket", "hopping", "jump up", "phone call",
    "play with phone", "type on a keyboard", "point to something", "take a selfie", "check time",
    "rub two hands", "nod head", "shake head", "wipe face", "salute", "put palms together", "cross hands",
    "sneeze or cough", "staggering", "falling", "touch head", "touch chest", "touch back", "touch neck",
    "nausea or vomiting", "fan self", "punch other person", "kick other person", "push other person",
    "pat other on back", "point at other person", "hugging", "give object", "touch other's pocket",
    "handshaking", "walk towards each other", "walk apart",
]


def _edges_to_matrix(edges):
    a = np.zeros((NUM_JOINTS, NUM_JOINTS), dtype=np.float32)
    for src, dst in edges:
        a[dst, src] = 1.0  # row = receiving joint, column = sending joint
    return a


def _normalise(a):
    """Divide every column by its sum, so each sending joint distributes a total weight of one."""
    deg = a.sum(axis=0)
    deg[deg == 0] = 1.0
    return a / deg


def adjacency() -> np.ndarray:
    """Three partitions of the neighbourhood (self, inward, outward), shape (3, V, V)."""
    return np.stack([
        np.eye(NUM_JOINTS, dtype=np.float32),
        _normalise(_edges_to_matrix(INWARD)),
        _normalise(_edges_to_matrix(OUTWARD)),
    ])
