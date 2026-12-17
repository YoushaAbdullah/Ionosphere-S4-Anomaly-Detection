"""Fetch a fixed HKOH autumn pilot from the documented SatRef HTTPS endpoints."""
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
import csv


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/autumn-equinox-01"
BASE = "https://rinex.geodetic.gov.hk/rinex3"


def get(job):
    day, hour = job
    base = f"{BASE}/{day:%Y/%j}/hkoh"
    prefix = f"HKOH00HKG_R_{day:%Y%j}"
    if hour is None:
        name = f"{prefix}0000_01D_GN.rnx.gz"
        url = f"{base}/{name}"
    else:
        name = f"{prefix}{hour:02}00_01H_01S_MO.crx.gz"
        url = f"{base}/1s/{name}"
    path = ROOT / "data" / name
    part = path.with_suffix(".part")
    if not path.exists():
        download = subprocess.run(
            ["curl", "-fsSL", "--retry", "1", "--max-time", "40", url, "-o", str(part)],
            capture_output=True, text=True,
        )
        if download.returncode:
            part.unlink(missing_ok=True)
            return day, hour, url, name, "", 0, download.stderr.strip()
        part.replace(path)
    with path.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
    return day, hour, url, name, digest, path.stat().st_size, ""


if __name__ == "__main__":
    jobs = [(date(year, 9, day), hour) for year in (2022, 2023, 2024)
            for day in range(16, 30) for hour in (None, 11, 12, 13)]
    with (OUT / "inputs.csv").open("w") as handle, ThreadPoolExecutor(7) as pool:
        writer = csv.writer(handle)
        writer.writerow(["date", "hour", "url", "file", "sha256", "bytes", "error"])
        for record in pool.map(get, jobs):
            writer.writerow(record)
            handle.flush()
