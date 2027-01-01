"""Saved objects as directories of plain NumPy and JSON files, without pickle.

    manifest.json    what the object is, its metadata, and the type and files of each column
    structure.npz    the arrays that the columns belong to, compressed
    *.npy            one file per column
    *.json           the categories of a column of text, whose `.npy` holds their codes
    *.wkb            the lines of a column of lines as well-known binary, one after the other; its
                     `.npy` holds the byte at which each one ends (no bytes: no line)

The columns are in groups, such as those of the nodes and those of the edges.

**The structure of a directory never changes.** Another save can add columns or replace them, from
an object with the same structure and metadata only.

**A save happens as a whole or not at all.** It writes the columns to new files, which nothing
reads until the manifest names them. The manifest is replaced last, in one step, and the files
that it no longer names are deleted after that. A save that is interrupted can leave files that the
manifest does not name. The same save, run again, writes over those it had begun.

**A directory takes one save at a time.** Of two saves that overlap, the one that ends last drops
the columns of the other, and a load during a save can look for a file that the save has deleted.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import shapely

from aperta.errors import DataError

_VERSION = 1  # of the files; another version is not read


def save(
    folder: Path,
    kind: str,
    metadata: dict,
    structure: dict[str, np.ndarray],
    columns: dict[str, dict],
) -> None:
    """Write an object of the class `kind` to a new directory, or its columns to the directory of
    the same object. Raises if the directory holds another one."""
    if (folder / "manifest.json").exists():
        manifest = _load_manifest(folder, kind)
        _check_same(folder, kind, manifest, metadata, structure)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        # mypy takes one of the names for `allow_pickle`, an argument that older NumPy lacks
        np.savez_compressed(folder / "structure.npz", **structure)  # type: ignore[arg-type]
        manifest = {
            "object": kind,
            "version": _VERSION,
            "columns_written": 0,
            "metadata": metadata,
            "columns": {group: {} for group in columns},
        }
    replaced: list[str] = []
    for group, values in columns.items():
        listed = manifest["columns"][group]
        for name, column in values.items():
            # The number makes the name of the file a new one, the rest is there to be read
            manifest["columns_written"] += 1
            readable = re.sub(r"[^A-Za-z0-9]+", "_", name)[:40]
            stem = f"{group}_{readable}_{manifest['columns_written']}"
            if name in listed:
                replaced += listed[name]["files"]
            listed[name] = _save_column(folder, stem, name, column)
    new = folder / "manifest.json.new"
    new.write_text(json.dumps(manifest, indent=2, default=pyproj.CRS.to_string), encoding="utf-8")
    new.replace(folder / "manifest.json")
    for file in replaced:
        (folder / file).unlink()


def load(folder: Path, kind: str) -> tuple[dict, dict[str, np.ndarray], dict[str, dict]]:
    """Metadata, structure and columns of a saved object, as they were passed to `save`, but a
    CRS in the metadata as text."""
    manifest = _load_manifest(folder, kind)
    with np.load(folder / "structure.npz") as arrays:
        structure = dict(arrays)
    columns = {
        group: {name: _load_column(folder, entry) for name, entry in listed.items()}
        for group, listed in manifest["columns"].items()
    }
    return manifest["metadata"], structure, columns


def _load_manifest(folder: Path, kind: str) -> dict:
    """The manifest of a saved object. Raises if there is none, one of another object, or one
    that names a file outside the directory."""
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DataError(
            f"There is no saved {kind} in `{folder}`: it has no `manifest.json`. That file is "
            "written last, so it is also missing after a save that was interrupted."
        ) from None
    found = manifest.get("version"), manifest.get("object")
    if found != (_VERSION, kind):
        raise DataError(
            f"`{folder}` holds version {found[0]} of a {found[1]}, and this can only be used with "
            f"version {_VERSION} of a {kind}."
        )
    # A directory can come from someone else, and `save` deletes the files that a manifest names
    for listed in manifest["columns"].values():
        for name, entry in listed.items():
            if not all(re.fullmatch(r"[A-Za-z0-9_]+\.[a-z]+", file) for file in entry["files"]):
                raise DataError(
                    f"The manifest in `{folder}` names files for the column `{name}` that `save` "
                    f"did not write there: {entry['files']}. It was changed by hand."
                )
    return manifest


def _check_same(folder: Path, kind: str, manifest: dict, metadata: dict, structure: dict) -> None:
    """Raises unless the directory holds an object with this metadata and this structure."""
    # A CRS equals its text in every notation, which two texts of it would not
    differs = [name for name, value in metadata.items() if value != manifest["metadata"][name]]
    with np.load(folder / "structure.npz") as saved:
        differs += [name for name in structure if not np.array_equal(saved[name], structure[name])]
    if differs:
        raise DataError(
            f"`{folder}` holds another {kind} than this one. They differ in {', '.join(differs)}, "
            f"and columns can only be added to the same {kind}. Save this one to another "
            "directory, or delete that one first."
        )


def _save_column(folder: Path, stem: str, name: str, column: np.ndarray | pd.Categorical) -> dict:
    """Write a column to files named `stem` and return its entry in the manifest: its type and its
    files, the `.npy` first."""
    entry: dict = {"type": "array", "files": [f"{stem}.npy"]}
    if isinstance(column, pd.Categorical):
        values = pd.api.types.infer_dtype(column.categories)
        if values not in ("string", "integer", "floating", "boolean", "empty"):
            raise DataError(
                f"Column `{name}` has categories that are neither text nor numbers ({values}), "
                "which cannot be saved. Turn them into strings."
            )
        files = [f"{stem}.npy", f"{stem}.json"]
        entry = {"type": "categories", "files": files, "ordered": bool(column.ordered)}
        categories = json.dumps(column.categories.tolist())
        (folder / f"{stem}.json").write_text(categories, encoding="utf-8")
        column = column.codes
    elif column.dtype == object:
        entry = {"type": "lines", "files": [f"{stem}.npy", f"{stem}.wkb"]}
        lines = [line or b"" for line in shapely.to_wkb(column)]
        (folder / f"{stem}.wkb").write_bytes(b"".join(lines))
        column = np.cumsum([len(line) for line in lines], dtype=np.int64)
    np.save(folder / f"{stem}.npy", column, allow_pickle=False)
    return entry


def _load_column(folder: Path, entry: dict) -> np.ndarray | pd.Categorical:
    array, *second = (folder / file for file in entry["files"])
    column = np.load(array)
    if entry["type"] == "categories":
        categories = json.loads(second[0].read_text(encoding="utf-8"))
        return pd.Categorical.from_codes(column, pd.Index(categories), ordered=entry["ordered"])
    if entry["type"] == "lines":
        wkb, ends = second[0].read_bytes(), column.tolist()
        return shapely.from_wkb([wkb[start:end] or None for start, end in zip([0, *ends], ends)])
    return column
