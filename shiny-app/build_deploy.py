"""
Build the folder that is uploaded to the app host (Posit Connect Cloud): only the files app.py reads.

    python shiny-app/build_deploy.py      # rerun after every annual update or app change
                                          # writes shiny-app/deploy/ucol_natural/ (gitignored)

Files are copied from the lists below and nothing else, so downloads, keys and other local files in
ucol_natural/ can't end up in the upload. If app.py reads a new file, add it here.
"""
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE / "ucol_natural"
OUT = HERE / "deploy" / "ucol_natural"
PYTHON = "3.13"            # version the pinned requirements.txt was tested with
MAX_MB = 1024              # Connect Cloud free plan upload limit (1 GiB)

FILES = [
    "app.py",
    "requirements.txt",
    "pipeline/naturalize.py",      # recompute_irrigation (Adjust Parameters)
    "pipeline/common.py",
    "spatial_data/UCOL.parquet",
    "spatial_data/all_UCOL_gages.parquet",
    "spatial_data/all_UCOL_basins.parquet",
    "spatial_data/ucrb_diversion_master_table.parquet",
    "spatial_data/storage_reservoirs.csv",
    "spatial_data/site_names.csv",
    "timeseries/basin_info.csv",
]


def main():
    # every spatial file named in app.py must be in the list
    named = set(re.findall(r'SPATIAL_DIR / "([^"]+)"', (APP / "app.py").read_text(encoding="utf-8")))
    missing = {f"spatial_data/{n}" for n in named} - set(FILES)
    if missing:
        raise SystemExit(f"app.py reads files that are not in FILES: {sorted(missing)}")

    # keep rsconnect-python/ (the uploader's record of the app's ID), so an upload updates the same app
    for old in OUT.iterdir() if OUT.exists() else []:
        if old.name != "rsconnect-python":
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    series = sorted((APP / "timeseries").glob("*.parquet"))
    for src in [APP / f for f in FILES] + series:
        dst = OUT / src.relative_to(APP)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    (OUT / ".python-version").write_text(PYTHON + "\n")

    mb = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1024 ** 2
    print(f"{len(FILES) + len(series) + 1} files ({len(series)} gages), {mb:.0f} MB -> {OUT}")
    if mb > MAX_MB:
        raise SystemExit(f"larger than the {MAX_MB} MB upload limit")


if __name__ == "__main__":
    main()
