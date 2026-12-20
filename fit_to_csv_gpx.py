#!/usr/bin/env python3
"""
Convert a Garmin FIT activity recorded with the BleSensor data field into
CSV and GPX, with external + internal temperature on every GPS trackpoint.

    pip install fitparse
    python fit_to_csv_gpx.py activity.fit          -> activity.csv, activity.gpx

Get the FIT file from Garmin Connect: activity -> gear icon -> Export Original
(unzip it), or copy it from GARMIN/Activity on the watch.
"""
import csv
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from fitparse import FitFile

SEMICIRCLE_TO_DEG = 180.0 / 2**31


def read_points(fit_path):
    points = []
    for msg in FitFile(str(fit_path)).get_messages("record"):
        v = {f.name: f.value for f in msg}
        lat, lon = v.get("position_lat"), v.get("position_long")
        if lat is None or lon is None or v.get("timestamp") is None:
            continue  # no GPS fix for this record
        ext, itn = v.get("ext_temp"), v.get("int_temp")
        if v.get("sensor_ok") == 0:  # sensor was disconnected/stale: values are leftovers
            ext = itn = None
        ele = v.get("enhanced_altitude", v.get("altitude"))
        points.append({
            "time": v["timestamp"].strftime("%Y-%m-%dT%H:%M:%SZ"),  # FIT times are UTC
            "lat": round(lat * SEMICIRCLE_TO_DEG, 7),
            "lon": round(lon * SEMICIRCLE_TO_DEG, 7),
            "ele": None if ele is None else round(ele, 1),
            "ext_temp": None if ext is None else round(ext, 2),
            "int_temp": None if itn is None else round(itn, 2),
        })
    return points


def write_csv(points, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["time", "lat", "lon", "ele", "ext_temp", "int_temp"])
        w.writeheader()
        w.writerows(points)


def write_gpx(points, path, name):
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<gpx version="1.1" creator="BleSensor fit_to_csv_gpx"',
        '  xmlns="http://www.topografix.com/GPX/1/1"',
        '  xmlns:gpxtpx="http://www.garmin.com/xmlschemas/TrackPointExtension/v1"',
        '  xmlns:bs="https://example.com/blesensor/v1">',
        f'  <trk><name>{escape(name)}</name><trkseg>',
    ]
    for p in points:
        out.append(f'    <trkpt lat="{p["lat"]}" lon="{p["lon"]}">')
        if p["ele"] is not None:
            out.append(f'      <ele>{p["ele"]}</ele>')
        out.append(f'      <time>{p["time"]}</time>')
        ext_parts = []
        # Standard Garmin ambient-temp tag (many apps understand this); uses internal temp
        if p["int_temp"] is not None:
            ext_parts.append(
                f'<gpxtpx:TrackPointExtension><gpxtpx:atemp>{p["int_temp"]}</gpxtpx:atemp>'
                f'</gpxtpx:TrackPointExtension>')
        if p["ext_temp"] is not None:
            ext_parts.append(f'<bs:ext_temp>{p["ext_temp"]}</bs:ext_temp>')
        if p["int_temp"] is not None:
            ext_parts.append(f'<bs:int_temp>{p["int_temp"]}</bs:int_temp>')
        if ext_parts:
            out.append('      <extensions>' + "".join(ext_parts) + '</extensions>')
        out.append('    </trkpt>')
    out += ['  </trkseg></trk>', '</gpx>']
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: fit_to_csv_gpx.py activity.fit")
    fit_path = Path(sys.argv[1])
    points = read_points(fit_path)
    if not points:
        sys.exit("No GPS records found in this FIT file.")
    with_temp = sum(1 for p in points if p["ext_temp"] is not None)
    write_csv(points, fit_path.with_suffix(".csv"))
    write_gpx(points, fit_path.with_suffix(".gpx"), fit_path.stem)
    print(f"{len(points)} trackpoints, {with_temp} with temperature -> "
          f"{fit_path.with_suffix('.csv').name}, {fit_path.with_suffix('.gpx').name}")


if __name__ == "__main__":
    main()
