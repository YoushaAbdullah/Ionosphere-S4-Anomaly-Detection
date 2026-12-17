"""Prepare GPS L1 C/N0 proxy labels and disjoint historical features from HKOH."""
import csv
import gzip
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/autumn-equinox-01"
DECODER = ROOT / ".venv/pilot-deps/hatanaka/bin/crx2rnx"
GPS_START = datetime(1980, 1, 6)
LIGHT = 299_792_458
OMEGA = 7.2921151467e-5
MU = 3.986005e14


def parse_obs(path, origin, s1, s2, slips):
    converted = subprocess.run(
        [str(DECODER)], input=gzip.decompress(path.read_bytes()),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    ).stdout.decode("ascii")
    gps_types = []
    reading_gps = False
    position, receiver = None, None
    sequence = iter(converted.splitlines())
    for line in sequence:
        label = line[60:].strip()
        if label == "END OF HEADER":
            break
        if label == "SYS / # / OBS TYPES":
            if line[0] != " ":
                reading_gps = line[0] == "G"
            if reading_gps:
                gps_types.extend(line[7:60].split())
        elif label == "APPROX POSITION XYZ":
            position = np.array([float(x) for x in line[:60].split()])
        elif label == "REC # / TYPE / VERS":
            receiver = line[:60].strip()
        elif label == "TIME OF FIRST OBS":
            assert line[48:51] == "GPS", line
        elif label == "INTERVAL":
            assert float(line[:10]) == 1.0
        elif label == "MARKER NAME":
            assert line[:60].strip() == "HKOH"
    i1, i2, phase = (3 + 16 * gps_types.index(code) for code in ("S1C", "S2W", "L1C"))
    for line in sequence:
        if not line.startswith(">"):
            raise ValueError(f"Unexpected epoch header {line}")
        status, count = int(line[31]), int(line[32:35])
        parts = line[1:31].split()
        if status != 0:
            for _ in range(count):
                next(sequence)
            continue
        instant = datetime(*map(int, parts[:5])) + timedelta(seconds=float(parts[5]))
        # In these years the daily broadcast navigation header confirms GPS–UTC = 18 s.
        offset = (instant - origin).total_seconds() - 18
        assert offset == int(offset)
        for _ in range(count):
            sat = next(sequence)
            if not (0 <= offset < s1.shape[1]) or sat[0] != "G":
                continue
            slot = int(sat[1:3]) - 1
            text1, text2 = sat[i1:i1 + 14].strip(), sat[i2:i2 + 14].strip()
            if text1:
                s1[slot, int(offset)] = float(text1)
            if text2:
                s2[slot, int(offset)] = float(text2)
            lli = sat[phase + 14:phase + 15].strip()
            if lli and int(lli) & 1:
                slips[slot, int(offset)] = True
    if position is None:
        raise ValueError("Missing receiver position")
    return position, receiver


def read_nav(path):
    lines = gzip.decompress(path.read_bytes()).decode("ascii").splitlines()
    nav = {i: [] for i in range(1, 33)}
    for k, line in enumerate(lines):
        label = line[60:].strip()
        if label == "LEAP SECONDS":
            assert int(line[:6]) == 18
        if label == "END OF HEADER":
            break
    for idx in range(k + 1, len(lines), 8):
        row = lines[idx]
        sat = int(row[1:3])
        toc = (datetime(*map(int, row[4:23].split())) - GPS_START).total_seconds()
        block = [[float(value.replace("D", "E")) for value in
                  (line[i:i + 19] for i in range(4, 80, 19))]
                 for line in lines[idx + 1:idx + 7]]
        if block[5][1] == 0:
            nav[sat].append((toc, np.ravel(block)))
    return {sat: sorted(records, key=lambda rec: rec[0]) for sat, records in nav.items()}


def geometry(nav, times, receiver):
    """GPS broadcast orbit and ECEF line of sight, with approximate light time."""
    elev = np.full(len(times), np.nan)
    az = elev.copy()
    x, y, z = receiver
    longitude = np.arctan2(y, x)
    rho = np.hypot(x, y)
    lat = np.arctan2(z, rho * (1 - .00669437999))
    for _ in range(5):
        radius = 6378137 / np.sqrt(1 - .00669437999 * np.sin(lat) ** 2)
        lat = np.arctan2(z + radius * .00669437999 * np.sin(lat), rho)
    if not nav:
        return elev, az
    toc = np.array([record[0] for record in nav])
    selections = np.searchsorted(toc, times, side="right") - 1
    for index in np.unique(selections[selections >= 0]):
        coords = nav[index][1]
        _, crs, dn, m0, cuc, eccentricity, cus, root, toe, cic, node, cis, inc0, crc, arg, drift, inc_rate = coords[:17]
        take = np.flatnonzero((selections == index) & (times - toc[index] <= 7200))
        transmit = times[take] - .075
        dt = (transmit % 604800 - toe + 302400) % 604800 - 302400
        mean = m0 + (np.sqrt(MU / root ** 6) + dn) * dt
        anomaly = mean.copy()
        for _ in range(10):
            anomaly = mean + eccentricity * np.sin(anomaly)
        arglat = np.arctan2(np.sqrt(1 - eccentricity ** 2) * np.sin(anomaly),
                            np.cos(anomaly) - eccentricity) + arg
        sin2, cos2 = np.sin(2 * arglat), np.cos(2 * arglat)
        u = arglat + cus * sin2 + cuc * cos2
        r = root ** 2 * (1 - eccentricity * np.cos(anomaly)) + crs * sin2 + crc * cos2
        inc = inc0 + inc_rate * dt + cis * sin2 + cic * cos2
        node = node + (drift - OMEGA) * dt - OMEGA * (toe + .075)
        px, py = r * np.cos(u), r * np.sin(u)
        dx = px * np.cos(node) - py * np.cos(inc) * np.sin(node) - x
        dy = px * np.sin(node) + py * np.cos(inc) * np.cos(node) - y
        dz = py * np.sin(inc) - z
        east = -np.sin(longitude) * dx + np.cos(longitude) * dy
        horizontal = np.cos(longitude) * dx + np.sin(longitude) * dy
        north = -np.sin(lat) * horizontal + np.cos(lat) * dz
        up = np.cos(lat) * horizontal + np.sin(lat) * dz
        elev[take] = np.degrees(np.arctan2(up, np.hypot(east, north)))
        az[take] = np.arctan2(east, north)
    return elev, az


def date_rows(args):
    key, files = args
    origin = datetime.fromisoformat(key).replace(hour=11)
    s1 = np.full((32, 10800), np.nan)
    s2 = s1.copy()
    slips = np.zeros(s1.shape, dtype=bool)
    receiver = set()
    position = None
    for role, path in files.items():
        if role:
            xyz, rx = parse_obs(path, origin, s1, s2, slips)
            receiver.add(rx)
            if position is not None:
                np.testing.assert_allclose(position, xyz, atol=.05, rtol=0)
            position = xyz
    if position is None or "" not in files:
        return [], [key, len(files), 0, 0, 0, 0, ""]
    nav = read_nav(files[""])
    candidate, passed_geometry, passed_track = 0, 0, 0
    rows = []
    minute = np.arange(12, 179, dtype=int)
    seconds = minute * 60
    midpoints = (origin - GPS_START).total_seconds() + seconds + 30 + 18
    for prn, snr in enumerate(s1, 1):
        candidate += int(np.any(np.isfinite(snr.reshape(-1, 60)[minute]), axis=1).sum())
        el, az = geometry(nav[prn], midpoints, position)
        passed_geometry += int(np.sum((el >= 30) & np.any(np.isfinite(snr.reshape(-1, 60)[minute]), axis=1)))
        power = 10 ** (snr / 10)
        track = np.isfinite(power) & (snr > 0.0) & ~slips[prn - 1]
        sums = np.r_[0, np.cumsum(np.where(track, power, 0.0))]
        valid = np.r_[0, np.cumsum(track)]
        for k, t, elevation, azimuth in zip(minute, seconds, el, az):
            if not elevation >= 30 or valid[t + 60] - valid[t - 60] != 120:
                continue
            passed_track += 1
            i = np.arange(t, t + 60)
            p = power[i] / ((sums[i] - sums[i - 60]) / 60)
            proxy = np.std(p) / p.mean()
            history = slice(t - 660, t - 60)
            # Identical rows for the two primary feature arms and all thresholds.
            if valid[t - 60] - valid[t - 660] != 600:
                continue
            l1, l2 = snr[history], s2[prn - 1, history]
            prior2 = l2[-60:]
            rows.append([key, k, prn, proxy, elevation, np.sin(azimuth), np.cos(azimuth),
                         l1[-60:].mean(), np.mean(prior2) if np.isfinite(prior2).all() else np.nan,
                         np.std(l1[-300:]), np.std(l1),
                         np.std(l2[-300:]) if np.isfinite(l2[-300:]).all() else np.nan,
                         np.std(l2) if np.isfinite(l2).all() else np.nan])
    return rows, [key, len(files), candidate, passed_geometry, passed_track, len(rows),
                  " | ".join(sorted(receiver))]


COLUMNS = ["date", "minute_after_11utc", "prn", "s4_proxy", "elevation", "az_sin",
           "az_cos", "l1_previous_mean", "l2_previous_mean", "l1_sd5", "l1_sd10",
           "l2_sd5", "l2_sd10"]


if __name__ == "__main__":
    by_date = {}
    with (RUN / "inputs.csv").open() as fh:
        for row in csv.DictReader(fh):
            jobs = by_date.setdefault(row["date"], {})
            if row["sha256"]:
                jobs[row["hour"]] = ROOT / "data" / row["file"]
    records, audit = [], []
    with ProcessPoolExecutor(3) as pool:
        for rows, summary in pool.map(date_rows, by_date.items()):
            print(summary, flush=True)
            records.extend(rows)
            audit.append(summary)
    pd.DataFrame(records, columns=COLUMNS).to_csv(RUN / "screening_rows.csv", index=False)
    pd.DataFrame(audit, columns=["date", "files", "observed", "elevation_ge_30",
                                 "valid_target_track", "eligible", "receiver"]
                 ).to_csv(RUN / "daily_attrition.csv", index=False)
