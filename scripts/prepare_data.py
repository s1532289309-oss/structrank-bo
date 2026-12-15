"""Download and verify all SSMuLA combinatorial landscapes, ProteinGym DMS datasets,
and aligned wild-type 3D PDB / AlphaFold2 protein structures.
"""

from __future__ import annotations

import argparse
import io
import time
import zipfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import requests

from structrank_bo.data.dms_loader import (
    PROTEINGYM_BENCHMARKS,
    SSMU_WT_SPECS,
    download_proteingym_files,
    get_wt_context,
    load_proteingym_landscape,
)
from structrank_bo.data.landscapes import load_landscape_csv
from structrank_bo.data.structures import ensure_scaffold_structure

ZENODO_URL = "https://zenodo.org/api/records/13910506/files/data.zip/content"
USER_AGENT = "structrank-bo/0.1"

DEFAULT_SSMU_DATASETS = ["GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C", "TrpB3D"]
DEFAULT_DMS_DATASETS = ["avGFP", "AAV2", "Pab1"]


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over an HTTP URL supporting RFC 7233 Range requests."""

    def __init__(self, url: str, retries: int = 5) -> None:
        self.headers = {"User-Agent": USER_AGENT}
        self.retries = retries
        self.session = requests.Session()
        r = self.session.head(url, allow_redirects=True, timeout=30, headers=self.headers)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["content-length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.pos + n - 1, self.size - 1)
        req_headers = dict(self.headers, Range=f"bytes={self.pos}-{end}")
        last_err: Optional[Exception] = None
        for attempt in range(self.retries):
            try:
                r = self.session.get(self.url, headers=req_headers, timeout=60)
                r.raise_for_status()
                data = r.content
                self.pos += len(data)
                return data
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Range read failed at bytes {self.pos}-{end}: {last_err}")


def extract_ssmu_from_zenodo(
    out_dir: Path,
    fasta_dir: Path,
    only: Optional[List[str]] = None,
) -> List[Path]:
    """Stream SSMuLA scale2max CSVs and WT FASTAs via HTTP Range requests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta_dir.mkdir(parents=True, exist_ok=True)
    rf = HTTPRangeFile(ZENODO_URL)
    extracted: List[Path] = []

    with zipfile.ZipFile(rf, "r") as zf:
        for info in zf.infolist():
            if info.filename.lower().endswith(".fasta") and "__macosx" not in info.filename.lower():
                fa_target = fasta_dir / Path(info.filename).name
                if not fa_target.exists():
                    fa_target.write_bytes(zf.read(info))
        members = [
            info for info in zf.infolist()
            if info.filename.lower().endswith(".csv")
            and "/scale2max/" in info.filename.lower()
            and "__macosx" not in info.filename.lower()
        ]
        for info in sorted(members, key=lambda i: i.compress_size):
            stem = Path(info.filename).stem
            if only is not None and stem not in only:
                continue
            target = out_dir / f"{stem}.csv"
            if target.exists() and target.stat().st_size == info.file_size:
                print(f"  [cached] {target.name}")
                extracted.append(target)
                continue
            t0 = time.perf_counter()
            data = zf.read(info)
            target.write_bytes(data)
            print(
                f"  Extracted {stem}.csv ({info.compress_size / 1e3:.1f} KB gz -> "
                f"{len(data) / 1e3:.1f} KB) in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            extracted.append(target)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare datasets and verified 3D PDB structures.")
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--skip_download", action="store_true")
    args = parser.parse_args()

    ls_dir = args.data_dir / "landscapes"
    fa_dir = args.data_dir / "fastas"
    pg_dir = args.data_dir / "proteingym"
    st_dir = args.data_dir / "structures"

    if not args.skip_download:
        print("[1/3] Streaming SSMuLA landscapes & FASTAs from Caltech Zenodo ...", flush=True)
        extract_ssmu_from_zenodo(ls_dir, fa_dir, only=DEFAULT_SSMU_DATASETS)

        print("[2/3] Downloading ProteinGym full-length DMS datasets (avGFP, AAV2, Pab1) ...", flush=True)
        download_proteingym_files(pg_dir, names=DEFAULT_DMS_DATASETS)

    print("[3/3] Downloading & verifying wild-type 3D PDB/AlphaFold structures ...", flush=True)
    diag_rows = []
    struct_rows = []

    for name in DEFAULT_SSMU_DATASETS:
        ctx = get_wt_context(name, fasta_dir=fa_dir, proteingym_dir=pg_dir)
        ls = load_landscape_csv(
            ls_dir / f"{name}.csv",
            name=name,
            wt_seq=ctx.wt_seq,
            scaffold_name=ctx.scaffold_name,
            active_positions=ctx.mut_positions_0based,
        )
        st = ensure_scaffold_structure(
            ctx.scaffold_name,
            ctx.wt_seq,
            required_positions=ls.active_positions,
            struct_dir=st_dir,
        )
        cov = float(np.mean(st.coord_mask[ls.active_positions] > 0.5))
        sub_d = st.sub_distance_matrix(ls.active_positions)
        mean_cb = float(np.mean(sub_d[np.triu_indices(len(ls.active_positions), k=1)]))
        min_cb = float(np.min(sub_d[np.triu_indices(len(ls.active_positions), k=1)]))
        row = {"dataset": name, "tier": "SSMuLA", "scaffold": ctx.scaffold_name, "source_3d": st.source_id,
               "wt_len": len(ctx.wt_seq), "mut_site_3d_cov": cov, "seq_ident": st.identity_fraction,
               "mean_site_cb_dist": mean_cb, "min_site_cb_dist": min_cb}
        row.update(ls.metadata)
        diag_rows.append(row)
        print(
            f"  [OK] {name:7s} | N={ls.n_variants:6d} | 3D={st.source_id:14s} | "
            f"site_cov={cov*100:5.1f}% | ident={st.identity_fraction*100:5.1f}% | "
            f"C_beta min/mean={min_cb:.1f}/{mean_cb:.1f} A",
            flush=True,
        )

    for name in DEFAULT_DMS_DATASETS:
        ls = load_proteingym_landscape(name, proteingym_dir=pg_dir)
        st = ensure_scaffold_structure(
            ls.scaffold_name,
            ls.wt_seq,
            required_positions=ls.active_positions,
            struct_dir=st_dir,
        )
        cov = float(np.mean(st.coord_mask[ls.active_positions] > 0.5))
        sub_d = st.sub_distance_matrix(ls.active_positions)
        tri = sub_d[np.triu_indices(len(ls.active_positions), k=1)]
        frac_contact = float(np.mean(tri <= 10.0))
        row = {"dataset": name, "tier": "ProteinGym", "scaffold": ls.scaffold_name, "source_3d": st.source_id,
               "wt_len": len(ls.wt_seq), "mut_site_3d_cov": cov, "seq_ident": st.identity_fraction,
               "mean_site_cb_dist": float(np.mean(tri)), "min_site_cb_dist": float(np.min(tri)),
               "frac_pairs_le_10A": frac_contact}
        row.update(ls.metadata)
        diag_rows.append(row)
        print(
            f"  [OK] {name:7s} | N={ls.n_variants:6d} | 3D={st.source_id:14s} | "
            f"site_cov={cov*100:5.1f}% | ident={st.identity_fraction*100:5.1f}% | "
            f"L_act={ls.n_sites} | pairs<=10A={frac_contact*100:.1f}%",
            flush=True,
        )

    out_csv = args.data_dir / "dataset_structure_summary.csv"
    pd.DataFrame(diag_rows).to_csv(out_csv, index=False)
    print(f"\nSaved verified dataset & 3D structure summary to {out_csv}")


if __name__ == "__main__":
    main()
