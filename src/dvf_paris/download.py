"""Téléchargement des fichiers DVF bruts (idempotent : un fichier déjà présent n'est pas re-téléchargé)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import requests

from dvf_paris.config import DEPARTEMENT, DVF_URL, RAW_DIR, YEARS

log = logging.getLogger(__name__)


def download_year(
    year: int, dep: str = DEPARTEMENT, dest: Path = RAW_DIR, force: bool = False
) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"dvf_{dep}_{year}.csv.gz"
    if path.exists() and not force:
        log.info("déjà présent : %s", path.name)
        return path
    url = DVF_URL.format(year=year, dep=dep)
    log.info("téléchargement %s", url)
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
        tmp.replace(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Télécharge les fichiers DVF géolocalisés.")
    parser.add_argument("--years", type=int, nargs="*", default=YEARS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for year in args.years:
        download_year(year, force=args.force)


if __name__ == "__main__":
    main()
