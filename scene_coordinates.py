"""Read geographic scene footprints from Landsat MTL JSON or TXT metadata."""

import json
import math
import re
from datetime import date
from pathlib import Path


def read_scene_coordinates(scene_directory: Path) -> dict:
    files = sorted(
        path for path in scene_directory.iterdir()
        if path.is_file() and path.name.upper().endswith(("_MTL.JSON", "_MTL.TXT"))
    )
    if not files:
        raise ValueError("No MTL JSON or TXT metadata found in this scene folder.")
    if len({path.stem.upper() for path in files}) > 1:
        raise ValueError("Multiple scene metadata sets found; select a folder containing one scene.")
    results = []
    errors = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8-sig")
            values = {}
            if path.suffix.lower() == ".json":
                def flatten(node):
                    if isinstance(node, dict):
                        for key, value in node.items():
                            if isinstance(value, dict):
                                flatten(value)
                            else:
                                values.setdefault(key.upper(), value)
                flatten(json.loads(text))
            else:
                for key, value in re.findall(r'^\s*([A-Z0-9_]+)\s*=\s*([^\r\n]+)', text, re.MULTILINE):
                    values.setdefault(key, value.strip().strip('"'))
            corners = {}
            for corner in ("UL", "UR", "LL", "LR"):
                lat = float(values[f"CORNER_{corner}_LAT_PRODUCT"])
                lon = float(values[f"CORNER_{corner}_LON_PRODUCT"])
                if not math.isfinite(lat) or not math.isfinite(lon) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
                    raise ValueError("Invalid geographic coordinates")
                corners[corner] = (lat, lon)
            datum = str(values.get("DATUM", "Unspecified"))
            try:
                capture_date = date.fromisoformat(str(values.get("DATE_ACQUIRED", ""))).isoformat()
            except ValueError:
                capture_date = None
            results.append({"corners": corners, "datum": datum,
                            "capture_date": capture_date,
                            "product_id": str(values.get("LANDSAT_PRODUCT_ID", path.stem[:-4])),
                            "source": path.name})
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"{path.name}: {error}")
    if not results:
        raise ValueError("Cannot read scene coordinates. " + "; ".join(errors))
    result = results[0]
    dates = {item["capture_date"] for item in results if item["capture_date"]}
    result["capture_date"] = next(iter(dates)) if len(dates) == 1 else None
    for other in results[1:]:
        if any(abs(a - b) > 0.00002 for corner in result["corners"]
               for a, b in zip(result["corners"][corner], other["corners"][corner])):
            raise ValueError("MTL JSON and TXT coordinates disagree; check the scene metadata.")
    corners = list(result["corners"].values())
    lat = sum(point[0] for point in corners) / 4
    # Average longitude around the first corner to handle the date line.
    anchor = corners[0][1]
    lon = anchor + sum((point[1] - anchor + 180) % 360 - 180 for point in corners) / 4
    result["center"] = (lat, (lon + 180) % 360 - 180)
    result["sources"] = [item["source"] for item in results]
    result["warnings"] = errors
    return result
