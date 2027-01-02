"""Checks shared by the modules of aperta: of what a caller passes, and of the size of a result.

A check that fails raises a `DataError` that uses the caller's name for the input. A `_check_*`
returns nothing; the others return what they checked or looked up, ready to work with.

A check that needs the classes of one module, or is for an argument that only one module has, is
in that module.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj

from aperta.errors import DataError


def _unique_ids(ids: pd.Index, name: str) -> pd.Index:
    """The ids in the form `_positions` searches; raises on ids missing or repeated."""
    _check_none_missing(ids, name)
    ids = ids.infer_objects()
    if ids.dtype.kind in "iu":  # a nullable type as the plain one, which `_positions` casts to
        ids = ids.astype(getattr(ids.dtype, "numpy_dtype", ids.dtype))
    if not ids.is_unique:
        raise DataError(f"`{name}` repeats ids, e.g. {list(ids[ids.duplicated()][:3])}.")
    return ids


def _check_none_missing(values: pd.Index, name: str) -> None:
    """Raises on missing values."""
    missing = np.asarray(values.isna())
    if missing.any():
        raise DataError(
            f"`{name}` has missing values: {missing.sum()} of them, the first at position "
            f"{missing.argmax()}."
        )


def _positions(index: pd.Index, ids, what: str, where: str = "the network") -> np.ndarray:
    """Position of each id in `index`; raises on ids that are not in it."""
    ids = pd.Index(ids)
    if isinstance(ids.dtype, pd.CategoricalDtype):  # as the values the categories stand for
        ids = pd.Index(np.asarray(ids))
    if index.dtype.kind in "iu" and ids.dtype != index.dtype:
        integers, exact = _as_integers(ids, index.dtype, what)
        pos = np.where(exact, index.get_indexer(integers), -1)
    else:
        pos = index.get_indexer(ids)
    missing = ids[pos < 0]
    if len(missing):
        raise DataError(
            f"{len(missing)} {what} ids not in {where}, e.g. {list(missing[:3])}; its ids "
            f"look like {list(index[:3])}."
        )
    return pos


def _as_integers(ids: pd.Index, dtype: np.dtype, what: str) -> tuple[np.ndarray, np.ndarray]:
    """`ids` as integers of `dtype`, and whether each of them is such an integer exactly.

    pandas compares integers with floats, and with integers of some other types, as
    floats, which cannot tell large integers apart: an id would find its neighbor.
    """
    ids = ids.infer_objects()  # numbers held as Python objects
    if ids.dtype.kind not in "iuf":
        return np.zeros(len(ids), dtype), np.zeros(len(ids), dtype=bool)
    exact = ~np.asarray(ids.isna())
    values = ids.to_numpy(dtype=getattr(ids.dtype, "numpy_dtype", ids.dtype), na_value=0)
    if values.dtype.kind == "f":
        bits = np.finfo(values.dtype).nmant + 1  # 53 for float64, 24 for float32
        whole = np.isfinite(values) & (values == np.floor(values))
        if (np.abs(values[whole]) >= 2.0**bits).any():
            raise DataError(
                f"The {what} ids are floats, which cannot tell integers above 2**{bits} apart. "
                "Pass them as integers (a missing value turns integers into floats)."
            )
        exact &= whole
        values = np.where(whole, values, 0).astype(np.int64)
    # Out of the range of `dtype` the cast wraps around: to another number or another sign
    integers = values.astype(dtype)
    exact &= (integers.astype(values.dtype) == values) & ((integers < 0) == (values < 0))
    return integers, exact


def _layer_ids(layer: pd.DataFrame | pd.Series, end: str) -> pd.Index:
    """The ids of a layer: a copy of its index."""
    if not isinstance(layer, (pd.DataFrame, pd.Series)):
        raise DataError(
            f"`{end}` must be a table or a Series indexed by the ids of the places, not a "
            f"{type(layer).__name__}."
        )
    return _unique_ids(pd.Index(layer.index, copy=True), end)


def _place_ids(values: pd.Series, name: str) -> pd.Index:
    """The ids of the places that a Series has a value for."""
    if not isinstance(values, pd.Series):
        raise DataError(
            f"`{name}` must be a Series indexed by the ids of the places, not a "
            f"{type(values).__name__}."
        )
    return _unique_ids(values.index, name)


def _places(layer, end: str) -> tuple[pd.Index, np.ndarray]:
    """Ids and coordinates (one row per place) of a layer."""
    if not isinstance(layer, (gpd.GeoDataFrame, gpd.GeoSeries)):
        raise DataError(
            f"`{end}` must be a GeoDataFrame or a GeoSeries, not a {type(layer).__name__}."
        )
    _check_projected(layer.crs, f"`{end}`", "Project it with `to_crs`.")
    ids = _layer_ids(layer, end)
    centroids = layer.geometry.centroid
    xy = np.column_stack([centroids.x.to_numpy(float), centroids.y.to_numpy(float)])
    nowhere = ~np.isfinite(xy).all(axis=1)
    if nowhere.any():
        raise DataError(
            f"{nowhere.sum()} places of `{end}` have no geometry, e.g. {list(ids[nowhere][:3])}."
        )
    return ids, xy


def _places_near(net_crs: pyproj.CRS | None, layer, end: str) -> tuple[pd.Index, np.ndarray]:
    """`_places` of a layer whose distances from a network are wanted; raises unless the two are in
    the same CRS, a projected one."""
    _check_projected(net_crs, "The network", "Build it from projected coordinates.")
    ids, xy = _places(layer, end)
    _check_same_crs(layer.crs, f"`{end}`", net_crs, "the network")
    return ids, xy


def _crs_name(crs: pyproj.CRS | None) -> str:
    return "no CRS" if crs is None else crs.to_string()


def _check_projected(crs: pyproj.CRS | None, name: str, advice: str) -> None:
    """Raises on a geographic CRS. An input without one is taken to be in units of distance."""
    if crs is not None and crs.is_geographic:
        raise DataError(
            f"{name} is in {_crs_name(crs)}, in degrees, which are no distances. {advice}"
        )


def _check_same_crs(
    crs: pyproj.CRS | None, name: str, other_crs: pyproj.CRS | None, other_name: str
) -> None:
    """Raises unless two inputs have the same CRS, or both have none."""
    if crs != other_crs:
        raise DataError(
            f"{name} is in {_crs_name(crs)} and {other_name} in {_crs_name(other_crs)}. Bring them "
            "into one coordinate system with `to_crs`."
        )


def _as_column(values, name: str) -> np.ndarray | pd.Categorical:
    """A column as numbers, booleans or categories, which strings become. Integers with gaps become
    floats; raises on integers too large for that. The result can share the memory of `values`: a
    caller that keeps it copies it."""
    series = pd.Series(values, copy=False).infer_objects()
    if series.dtype == object:  # numbers beside `pd.NA`, which beside NaN are floats
        series = series.mask(series.isna(), np.nan).infer_objects()
    kind = pd.api.types.infer_dtype(series)
    if kind == "empty":  # no value on any row, or no rows: numbers that are all missing
        return np.full(len(series), np.nan)
    if kind == "categorical" and pd.api.types.infer_dtype(series.cat.categories) != "string":
        _as_column(series.cat.categories, name)  # raises unless a column could hold the categories
    if kind in ("string", "categorical"):
        return pd.Categorical(series)
    array = series.to_numpy()
    if array.dtype.kind == "f" and getattr(getattr(values, "dtype", None), "kind", None) != "f":
        # The values were not all floats before: look for integers that the change has rounded
        bits = np.finfo(array.dtype).nmant + 1  # 53 for float64, 24 for float32
        large = np.abs(array) >= 2.0**bits
        if large.any() and any(
            isinstance(value, (int, np.integer)) for value in np.asarray(values, object)[large]
        ):
            raise DataError(
                f"Column `{name}` holds integers above 2**{bits} beside gaps or decimals. That "
                "makes them floats, which cannot tell such integers apart. Fill the gaps, or pass "
                "the column as strings."
            )
    if array.dtype.kind in "biuf":
        return array
    if kind == "boolean":
        raise DataError(
            f"Column `{name}` holds booleans with gaps, and a boolean cannot be missing. Fill "
            "the gaps, or pass the column as numbers (1, 0 and NaN)."
        )
    raise DataError(
        f"Column `{name}` must hold numbers, booleans or strings, or categories of these. Turn "
        "other values, such as dates, into strings."
    )


def _as_numbers(values, name: str, dtype: type | None = np.float64) -> np.ndarray:
    """A copy of a column as `dtype` (None: as it is); raises on strings and categories."""
    column = _as_column(values, name)
    if isinstance(column, pd.Categorical):
        raise DataError(f"`{name}` holds text or categories, not numbers.")
    return np.array(column, dtype)


def _as_weights(values, name: str, ids: pd.Index | pd.Series) -> np.ndarray:
    """`values` as weights; raises on one that is negative, missing or infinite. `ids` are those
    of the places or edges they belong to."""
    weight = _as_numbers(values, name)
    invalid = ~((weight >= 0) & (weight < np.inf))
    if invalid.any():
        raise DataError(
            f"`{name}` has {invalid.sum()} values that are negative, missing or infinite, e.g. "
            f"for {list(ids[invalid].unique()[:3])}."
        )
    return weight


def _as_positions(values, size: int, name: str, dtype: type) -> np.ndarray:
    """`values` as a new array of `dtype`; raises unless they are positions below `size`."""
    values = np.asarray(values)
    if values.shape == (0,):  # an empty list has no type of its own
        return np.empty(0, dtype)
    flat_integers = values.ndim == 1 and values.dtype.kind in "iu"
    if not flat_integers or values.min() < 0 or values.max() >= size:
        raise DataError(
            f"`{name}` must be a flat array of positions: integers from 0 to {size - 1}."
        )
    return values.astype(dtype)


def _as_offsets(offsets, n_origins: int, n_pairs: int) -> np.ndarray:
    """`offsets` as a new array; raises unless they divide the pairs among the origins."""
    offsets = _as_positions(offsets, n_pairs + 1, "offsets", np.int64)
    fits = len(offsets) == n_origins + 1 and offsets[0] == 0 and offsets[-1] == n_pairs
    if not fits or (np.diff(offsets) < 0).any():
        raise DataError(
            "`offsets` must have one value per origin and one more, rising from 0 to the "
            "number of pairs."
        )
    return offsets


def _check_columns(table: pd.DataFrame, name: str, columns: list[str]) -> None:
    if not isinstance(table, pd.DataFrame) or not set(columns) <= set(table):
        raise DataError(f"`{name}` must be a table with the columns `{'`, `'.join(columns)}`.")


def _check_length(values, n: int, name: str, what: str) -> None:
    if not pd.api.types.is_list_like(values):
        raise DataError(f"`{name}` must hold one value for each of {n} {what}, not {values!r}.")
    if len(values) != n:
        raise DataError(f"`{name}` has {len(values)} values for {n} {what}.")


def _as_limit(limit: float | None, name: str) -> float:
    """The limit of a cost or a distance as a float, `inf` for None; raises on one below 0."""
    value = np.asarray(np.inf if limit is None else limit)
    # Not `>= 0` is also true of NaN, which nothing is within
    if value.ndim or value.dtype.kind not in "iuf" or not value >= 0:
        raise DataError(
            f"`{name}` must be a number from 0 up, or None for no limit, not {limit!r}."
        )
    return float(value)


def _check_count(n: int, name: str, least: int = 1) -> None:
    if not (isinstance(n, (int, np.integer)) and n >= least):
        raise DataError(f"`{name}` must be a whole number from {least} up, not {n!r}.")


def _check_size(
    n: float,
    limit: float | None,
    item_size: int,
    how_exact: str = "",
    advice: str = "Pass fewer pairs",
    what: str = "pairs",
) -> None:
    """Raises if a result has more pairs, or more of another `what`, than the limit of the call,
    its argument `max_<what>`. `item_size` is the number of bytes for each, and `how_exact` a word
    before the numbers, such as "about "."""
    if limit is not None and n > limit:
        raise DataError(
            f"The result would have {how_exact}{n:,.0f} {what} and take {how_exact}"
            f"{n * item_size / 1e9:,.1f} GB. {advice}, or raise the limit (`max_{what}`, now "
            f"{limit:,.0f})."
        )
