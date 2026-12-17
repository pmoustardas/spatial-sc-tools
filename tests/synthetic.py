"""Small synthetic inputs for tests: Visium HD files, ImageJ ROI zips, TIFF images."""

from __future__ import annotations

import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def write_visium_dir(
    folder: Path,
    n_side: int = 20,
    bin_px: float = 10.0,
    n_genes: int = 6,
    seed: int = 0,
    n_not_in_matrix: int = 0,
    off_tissue: bool = False,
    probe_set: bool = False,
    raw_extra_genes: int = 0,
) -> Path:
    """Write a minimal Space Ranger output folder.

    Contains filtered_feature_bc_matrix.h5 and tissue_positions.parquet.

    Bins form an ``n_side`` x ``n_side`` grid with centres at
    ((col + 0.5) * bin_px, (row + 0.5) * bin_px). The last ``n_not_in_matrix`` bins are listed
    in tissue_positions but absent from the matrix, as for out-of-tissue bins in real data
    (``off_tissue=True``: marked ``in_tissue = 0``, as Space Ranger does).

    ``probe_set=True`` records the genes as a probe set (``features/target_sets``), as Visium
    HD does. ``raw_extra_genes`` > 0 also writes raw_feature_bc_matrix.h5, as Space Ranger
    does: every bin (also those not in the filtered matrix), and that many more genes
    (outside the probe set, with few counts) placed between the probe-set genes; the first of
    them is named like a probe-set gene ("Gene1"), as repeated gene names occur in real data.
    """
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, cols = np.divmod(np.arange(n_side * n_side), n_side)
    barcodes = np.array([f"s_002um_{r:05d}_{c:05d}-1" for r, c in zip(rows, cols, strict=True)])
    in_tissue = np.ones(len(barcodes), dtype=int)
    if off_tissue and n_not_in_matrix:
        in_tissue[-n_not_in_matrix:] = 0
    pd.DataFrame(
        {
            "barcode": barcodes,
            "in_tissue": in_tissue,
            "array_row": rows,
            "array_col": cols,
            "pxl_row_in_fullres": (rows + 0.5) * bin_px,
            "pxl_col_in_fullres": (cols + 0.5) * bin_px,
        }
    ).to_parquet(folder / "tissue_positions.parquet")

    in_matrix = barcodes[: len(barcodes) - n_not_in_matrix]
    counts = rng.integers(0, 4, size=(len(in_matrix), n_genes))  # bins x genes
    ids = [f"ENSG{i:05d}" for i in range(n_genes)]
    genes = [f"Gene{i}" for i in range(n_genes)]
    _write_10x_h5(
        folder / "filtered_feature_bc_matrix.h5", in_matrix, counts, ids, genes,
        # Space Ranger stores the positions as text in the filtered matrix, as numbers in the raw
        [str(k).encode() for k in range(n_genes)] if probe_set else None,
    )  # fmt: skip
    if raw_extra_genes:
        # every bin; the filtered bins keep their counts
        raw_bins = rng.integers(0, 4, size=(len(barcodes), n_genes))
        raw_bins[: len(in_matrix)] = counts
        extra = rng.integers(0, 2, size=(len(barcodes), raw_extra_genes))
        # extra genes between the probe-set genes: probe gene k, then extra gene k, ...
        order, raw_ids, raw_names, columns = [], [], [], []
        for k in range(max(n_genes, raw_extra_genes)):
            if k < n_genes:
                order.append(len(columns))
                columns.append(raw_bins[:, k])
                raw_ids.append(ids[k])
                raw_names.append(genes[k])
            if k < raw_extra_genes:
                columns.append(extra[:, k])
                raw_ids.append(f"ENSX{k:05d}")
                raw_names.append("Gene1" if k == 0 else f"Extra{k}")
        _write_10x_h5(
            folder / "raw_feature_bc_matrix.h5", barcodes, np.column_stack(columns), raw_ids,
            raw_names, np.asarray(order, np.uint32) if probe_set else None,
        )  # fmt: skip
    return folder


def _write_10x_h5(path, barcodes, counts, ids, names, probe_set_positions=None):
    """A 10x feature-barcode matrix .h5 (bins x genes ``counts``), optionally with a probe set
    (``features/target_sets``: the positions of its genes, as numbers or as text)."""
    csc = pd.DataFrame(np.asarray(counts).T)  # genes x barcodes, stored column-wise (CSC)
    data, indices, indptr = [], [], [0]
    for j in range(csc.shape[1]):
        col = csc.iloc[:, j].to_numpy()
        nz = np.flatnonzero(col)
        data.extend(col[nz])
        indices.extend(nz)
        indptr.append(len(data))
    n_genes = len(ids)
    with h5py.File(path, "w") as f:
        m = f.create_group("matrix")
        m["barcodes"] = np.asarray(barcodes).astype("S")
        m["data"] = np.asarray(data, dtype=np.int32)
        m["indices"] = np.asarray(indices, dtype=np.int64)
        m["indptr"] = np.asarray(indptr, dtype=np.int64)
        m["shape"] = np.asarray([n_genes, len(barcodes)], dtype=np.int32)
        feat = m.create_group("features")
        feat["id"] = np.array(ids, dtype="S")
        feat["name"] = np.array(names, dtype="S")
        feat["feature_type"] = np.array(["Gene Expression"] * n_genes, dtype="S")
        feat["genome"] = np.array(["GRCh38"] * n_genes, dtype="S")
        feat["_all_tag_keys"] = np.array(["genome"], dtype="S")
        if probe_set_positions is not None:
            sets = feat.create_group("target_sets")
            sets["Test Probe Set v1.0"] = np.asarray(probe_set_positions)


def write_roi_zip(
    path: Path, polygons: dict[str, np.ndarray], points: dict[str, np.ndarray] | None = None
) -> Path:
    """Write an ImageJ ROI .zip: one polygon ROI per {name: (N, 2) xy array}, and one point
    ROI (ImageJ's point / multi-point tool) per entry of ``points``."""
    import roifile

    rois = [(n, p, roifile.ROI_TYPE.POLYGON) for n, p in polygons.items()]
    rois += [(n, p, roifile.ROI_TYPE.POINT) for n, p in (points or {}).items()]
    with zipfile.ZipFile(path, "w") as z:
        for name, pts, roitype in rois:
            roi = roifile.ImagejRoi.frompoints(np.asarray(pts, dtype=float))
            roi.roitype = roitype
            roi.name = name
            z.writestr(f"{name}.roi", roi.tobytes())
    return path


def square(x: float, y: float, size: float, clockwise: bool = False) -> np.ndarray:
    """Corner points of an axis-aligned square with top-left corner (x, y)."""
    pts = np.array([[x, y], [x + size, y], [x + size, y + size], [x, y + size]], dtype=float)
    return pts[::-1] if clockwise else pts


# ---------------------------------------------------------------- CosMx flat-file export

COSMX_SIZE = (80, 60)  # (width, height) of the FOV images
# Two cells in the label mask, as (row slice, column slice), and the FOV positions.
COSMX_CELLS = {1: (slice(10, 30), slice(10, 30)), 2: (slice(30, 50), slice(40, 70))}
COSMX_FOV_POSITIONS = {1: (1000.0, 5000.0), 2: (1080.0, 5000.0)}


def write_cosmx_export(folder: Path, n_per_cell: int = 40, seed: int = 0) -> dict:
    """A small CosMx flat-file export: 2 FOVs with images, cell labels, transcripts.

    Transcripts are drawn at known image positions (x right, y down) and written in CosMx's
    convention (y counted upwards from the bottom, pixel centres at whole numbers). Returns
    the image positions per FOV 1 transcript (DataFrame) for checking.
    """
    import tifffile
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    width, height = COSMX_SIZE
    rng = np.random.default_rng(seed)
    labels = np.zeros((height, width), np.uint16)
    for cell, (rows, cols) in COSMX_CELLS.items():
        labels[rows, cols] = cell
    rows_out = []
    for fov, (x0, y0) in COSMX_FOV_POSITIONS.items():
        for sub in ("CellLabels", "CellComposite"):
            (folder / sub).mkdir(exist_ok=True)
        tifffile.imwrite(folder / "CellLabels" / f"CellLabels_F{fov:03d}.tif", labels)
        Image.fromarray(np.zeros((height, width, 3), np.uint8)).save(
            folder / "CellComposite" / f"CellComposite_F{fov:03d}.jpg"
        )
        # Image positions: inside each cell, plus some outside any cell
        points = []
        for cell, (rows, cols) in COSMX_CELLS.items():
            for _ in range(n_per_cell):
                x = rng.uniform(cols.start + 0.1, cols.stop - 0.1)
                y = rng.uniform(rows.start + 0.1, rows.stop - 0.1)
                points.append((x, y, cell))
        for _ in range(10):
            points.append((rng.uniform(72, 79), rng.uniform(2, 8), 0))
        genes = ["GeneA", "GeneB", "GeneC", "NegPrb1"]
        for k, (x, y, cell) in enumerate(points):
            x_local, y_local = x - 0.5, height + 0.5 - y
            rows_out.append({
                "fov": fov, "cell_ID": cell, "x_global_px": x0 + x_local,
                "y_global_px": y0 + y_local, "x_local_px": x_local, "y_local_px": y_local,
                "z": k % 3, "target": genes[k % 4], "CellComp": "Nuclear" if cell else "0",
                "x_img": x, "y_img": y,
            })  # fmt: skip
    tx = pd.DataFrame(rows_out)
    tx.drop(columns=["x_img", "y_img"]).to_csv(folder / "Sample_tx_file.csv", index=False)
    pd.DataFrame(
        [
            {"fov": f, "x_global_px": x, "y_global_px": y}
            for f, (x, y) in COSMX_FOV_POSITIONS.items()
        ]
    ).to_csv(folder / "Sample_fov_positions_file.csv", index=False)
    meta = [
        {"fov": f, "cell_ID": c, "Area": (r.stop - r.start) * (cc.stop - cc.start)}
        for f in COSMX_FOV_POSITIONS
        for c, (r, cc) in COSMX_CELLS.items()
    ]
    pd.DataFrame(meta).to_csv(folder / "Sample_metadata_file.csv", index=False)
    return tx[tx["fov"] == 1].reset_index(drop=True)


def to_atomx_format(folder: Path) -> None:
    """Rewrite a legacy export (write_cosmx_export) the way AtoMx SIP (v1.3.2) exports it.

    As described by NanoString ("Comparing AtoMx SIP flat files with the legacy format"):
    gzip-compressed files, ``FOV`` instead of ``fov`` and new ``x/y_global_mm`` columns in
    the FOV positions, ``CellComp`` "None" instead of "0", negative probes named
    ``Negative...``, a study-wide ``cell`` / ``cell_id`` column. Images are unchanged.
    """
    tx = pd.read_csv(folder / "Sample_tx_file.csv")
    tx["CellComp"] = tx["CellComp"].replace("0", "None")
    tx["target"] = tx["target"].replace("NegPrb1", "Negative1")
    tx["cell"] = [f"c_1_{f}_{c}" for f, c in zip(tx["fov"], tx["cell_ID"], strict=True)]
    tx.to_csv(folder / "Sample_tx_file.csv.gz", index=False)
    pos = pd.read_csv(folder / "Sample_fov_positions_file.csv").rename(columns={"fov": "FOV"})
    pos["x_global_mm"] = pos["x_global_px"] * 0.12028 / 1000
    pos["y_global_mm"] = pos["y_global_px"] * 0.12028 / 1000
    pos.to_csv(folder / "Sample_fov_positions_file.csv.gz", index=False)
    meta = pd.read_csv(folder / "Sample_metadata_file.csv")
    meta["cell_id"] = [f"c_1_{f}_{c}" for f, c in zip(meta["fov"], meta["cell_ID"], strict=True)]
    meta["slide_ID"] = 1
    meta.to_csv(folder / "Sample_metadata_file.csv.gz", index=False)
    for name in ("tx_file", "fov_positions_file", "metadata_file"):
        (folder / f"Sample_{name}.csv").unlink()
