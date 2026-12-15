"""Nearby hospitals / clinics / pharmacies using free OpenStreetMap services
(Nominatim for geocoding, Overpass for searching). No API key needed."""
import math

import requests

HEADERS = {"User-Agent": "HealthPredictionSystem-StudentProject/1.0"}
OVERPASS = ["https://overpass-api.de/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter"]
KINDS = {"Hospital": "hospital", "Clinic": "clinic", "Doctor's office": "doctors",
         "Pharmacy": "pharmacy"}


def haversine(lat1, lon1, lat2, lon2):
    """Distance in km."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * math.asin(math.sqrt(a))


def geocode(place):
    """Returns (lat, lon, label) or None."""
    r = requests.get("https://nominatim.openstreetmap.org/search",
                     params={"q": place, "format": "json", "limit": 1},
                     headers=HEADERS, timeout=12)
    r.raise_for_status()
    data = r.json()
    if not data:
        return None
    return float(data[0]["lat"]), float(data[0]["lon"]), data[0]["display_name"]


def nearby(lat, lon, radius_km, kinds, limit=30):
    amenities = "|".join(KINDS[k] for k in kinds)
    q = (f'[out:json][timeout:25];nwr["amenity"~"^({amenities})$"]'
         f'(around:{int(radius_km * 1000)},{lat},{lon});out center tags 150;')
    last_err = None
    for url in OVERPASS:
        try:
            r = requests.post(url, data={"data": q}, headers=HEADERS, timeout=30)
            r.raise_for_status()
            elements = r.json().get("elements", [])
            break
        except Exception as e:  # try the mirror
            last_err = e
    else:
        raise last_err
    out = []
    for el in elements:
        tags = el.get("tags", {})
        la = el.get("lat") or el.get("center", {}).get("lat")
        lo = el.get("lon") or el.get("center", {}).get("lon")
        if la is None or lo is None:
            continue
        out.append({
            "name": tags.get("name") or f"(unnamed {tags.get('amenity', 'facility')})",
            "type": tags.get("amenity", "").replace("doctors", "doctor's office").title(),
            "km": round(haversine(lat, lon, la, lo), 2),
            "phone": tags.get("phone") or tags.get("contact:phone") or "",
            "hours": tags.get("opening_hours", ""),
            "emergency": tags.get("emergency", ""),
            "lat": la, "lon": lo,
            "map": f"https://www.google.com/maps/search/?api=1&query={la},{lo}",
        })
    out.sort(key=lambda x: x["km"])
    return out[:limit]
