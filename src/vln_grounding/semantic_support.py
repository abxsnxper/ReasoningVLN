"""
semantic_support.py -- turn a cited landmark noun into ground-truth mask evidence.

Reads the hidden semantic + depth observations (the model never sees these) and
answers: is the cited landmark actually visible, where is it, how near is it.

HABITAT SEAM (validate with dump_categories.py before trusting numbers):
MP3D semantic pixels are integer instance ids. `build_id2name` maps id -> lower-
case category name using habitat-sim 0.3.3's semantic_scene. Two possible keyings
exist (pixel value == list index, or == last token of obj.id); the dump script
prints both so we can pin the correct one. Default: list index (`key="index"`).

Everything below build_id2name is pure numpy and unit-tested without habitat.
"""

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

# Small synonym lexicon: VLM noun -> MP3D-ish category names it may appear under.
# Extend from the real category list the dump script prints.
SYNONYMS: Dict[str, Set[str]] = {
    "sofa": {"sofa", "couch"},
    "couch": {"sofa", "couch"},
    "tv": {"tv", "television", "tv_monitor", "monitor"},
    "television": {"tv", "television", "tv_monitor", "monitor"},
    "table": {"table", "coffee_table", "dining_table", "desk"},
    "desk": {"desk", "table"},
    "chair": {"chair", "armchair", "stool", "seating"},
    "door": {"door", "doorway"},
    "doorway": {"door", "doorway"},
    "stairs": {"stairs", "stairway", "staircase", "steps"},
    "bed": {"bed"},
    "sink": {"sink"},
    "toilet": {"toilet"},
    "plant": {"plant", "potted_plant", "flowerpot"},
    "counter": {"counter", "countertop"},
    "cabinet": {"cabinet", "cupboard"},
    "fireplace": {"fireplace"},
    "window": {"window"},
    "picture": {"picture", "painting", "wall_decoration"},
    "shelf": {"shelf", "shelving", "bookshelf"},
    "rug": {"rug", "carpet", "mat"},
    "refrigerator": {"refrigerator", "fridge"},
    "mirror": {"mirror"},
    "bathtub": {"bathtub", "tub"},
    "curtain": {"curtain", "drapes"},
}


def norm_noun(word: Optional[str]) -> str:
    return (word or "").strip().lower().replace("-", "_").replace(" ", "_")


def candidate_categories(noun: str, allow_list: Optional[Set[str]] = None) -> Set[str]:
    """Expand a cited noun to candidate category names, intersected with the
    reviewed allow_list when one is provided (§10: only auto-verify trusted cats)."""
    n = norm_noun(noun)
    cats = set(SYNONYMS.get(n, {n}))
    cats.add(n)
    if allow_list is not None:
        cats = {c for c in cats if c in allow_list}
    return cats


# --------------------------------------------------------------------------- #
# HABITAT SEAM
# --------------------------------------------------------------------------- #
def build_id2name(semantic_scene, key: str = "index") -> Dict[int, str]:
    """instance-id -> lowercase category name, for habitat-sim 0.3.3 MP3D.

    key="index"     : pixel value is the position of the object in scene.objects
    key="id_suffix" : pixel value is int(obj.id.split('_')[-1])
    Use dump_categories.py to confirm which keying is correct for your build.
    """
    out: Dict[int, str] = {}
    objs = getattr(semantic_scene, "objects", []) or []
    for idx, obj in enumerate(objs):
        if obj is None:
            continue
        name = ""
        cat = getattr(obj, "category", None)
        if cat is not None:
            try:
                name = cat.name()
            except TypeError:
                name = getattr(cat, "name", "") or ""
            except Exception:
                name = ""
        name = (name or "").strip().lower()
        if key == "index":
            out[idx] = name
        else:  # id_suffix
            try:
                out[int(str(obj.id).split("_")[-1])] = name
            except Exception:
                out[idx] = name
    return out


# --------------------------------------------------------------------------- #
# PURE NUMPY (unit-tested without habitat)
# --------------------------------------------------------------------------- #
def mask_for_categories(semantic_obs: np.ndarray, id2name: Dict[int, str],
                        target_names: Set[str]) -> np.ndarray:
    """Boolean mask of pixels whose instance-id maps to one of target_names."""
    sem = np.asarray(semantic_obs)
    if sem.ndim == 3:
        sem = sem[..., 0]
    wanted_ids = [i for i, nm in id2name.items() if nm in target_names]
    if not wanted_ids:
        return np.zeros(sem.shape, dtype=bool)
    return np.isin(sem, wanted_ids)


def mask_stats(mask: np.ndarray, depth: Optional[np.ndarray] = None
               ) -> Tuple[float, Optional[float], Optional[float]]:
    """Return (pixel_fraction, centroid_x_frac, median_masked_depth_m)."""
    m = np.asarray(mask, dtype=bool)
    total = m.size
    n = int(m.sum())
    frac = n / total if total else 0.0
    if n == 0:
        return 0.0, None, None
    ys, xs = np.nonzero(m)
    cx_frac = float(xs.mean()) / m.shape[1]
    med_depth = None
    if depth is not None:
        d = np.asarray(depth)
        if d.ndim == 3:
            d = d[..., 0]
        vals = d[ys, xs]
        vals = vals[vals > 0]
        if vals.size:
            med_depth = float(np.median(vals))
    return frac, cx_frac, med_depth

# --------------------------------------------------------------------------- #
# Matterport3D region (room) lookup
# --------------------------------------------------------------------------- #
# Region boxes don't always start exactly at floor height, so the agent's floor
# position is lifted this much before the containment test.
REGION_LIFT = 0.5


def region_at(regions, pos):
    """(category, region_id, aabb_min, aabb_max) of the smallest semantic-scene
    region whose axis-aligned box contains pos + REGION_LIFT (metres, up);
    ("none", None, None, None) if no region contains it. `regions` is
    sim.semantic_scene.regions."""
    p = np.array(pos, dtype=float) + np.array([0.0, REGION_LIFT, 0.0])
    best = None
    for r in regions:
        if r is None or r.category is None:
            continue
        lo, hi = np.array(r.aabb.min), np.array(r.aabb.max)
        if np.all(p >= lo) and np.all(p <= hi):
            vol = float(np.prod(hi - lo))
            if best is None or vol < best[0]:
                best = (vol, r.category.name(), r.id, lo, hi)
    return best[1:] if best else ("none", None, None, None)
