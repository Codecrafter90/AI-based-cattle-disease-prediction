"""Look up nearby veterinary offices using OpenStreetMap public data."""

import json
import math
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
SEARCH_RADIUS_METERS = 25000
MAX_RESULTS = 5
USER_AGENT = "CattleCareAI/1.0 (nearby veterinary office lookup)"


class LocationNotFoundError(ValueError):
    """The supplied town or postal code could not be geocoded."""


class VeterinaryDirectoryError(RuntimeError):
    """A public directory request failed or returned invalid data."""


def _request_json(url, params):
    request = Request(
        f"{url}?{urlencode(params)}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise VeterinaryDirectoryError("The OpenStreetMap directory request failed.") from exc


def _distance_km(latitude, longitude, other_latitude, other_longitude):
    earth_radius_km = 6371.0
    latitude_delta = math.radians(other_latitude - latitude)
    longitude_delta = math.radians(other_longitude - longitude)
    haversine = (
        math.sin(latitude_delta / 2) ** 2
        + math.cos(math.radians(latitude))
        * math.cos(math.radians(other_latitude))
        * math.sin(longitude_delta / 2) ** 2
    )
    return 2 * earth_radius_km * math.asin(math.sqrt(haversine))


def find_veterinary_offices(location):
    """Return up to five nearest listed offices within 25 km of a place."""
    location = location.strip()
    if not location:
        raise ValueError("Enter a town, district, or postal code.")

    geocoded = _request_json(
        NOMINATIM_URL, {"q": location, "format": "jsonv2", "limit": 1}
    )
    if not isinstance(geocoded, list) or not geocoded:
        raise LocationNotFoundError(location)

    try:
        latitude = float(geocoded[0]["lat"])
        longitude = float(geocoded[0]["lon"])
    except (KeyError, TypeError, ValueError) as exc:
        raise VeterinaryDirectoryError("The location service returned invalid coordinates.") from exc
    if (
        not math.isfinite(latitude)
        or not math.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        raise VeterinaryDirectoryError("The location service returned invalid coordinates.")

    query = (
        '[out:json][timeout:20];'
        f'nwr(around:{SEARCH_RADIUS_METERS},{latitude},{longitude})'
        '["amenity"="veterinary"];out center tags;'
    )
    directory = _request_json(OVERPASS_URL, {"data": query})
    if not isinstance(directory, dict) or not isinstance(directory.get("elements"), list):
        raise VeterinaryDirectoryError("The veterinary directory returned invalid data.")
    if directory.get("remark"):
        raise VeterinaryDirectoryError("The veterinary directory is temporarily unavailable.")

    offices = []
    for element in directory["elements"]:
        if not isinstance(element, dict):
            continue
        tags = element.get("tags", {})
        if not isinstance(tags, dict):
            continue
        coordinates = element.get("center", element)
        if not isinstance(coordinates, dict):
            continue
        try:
            office_latitude = float(coordinates["lat"])
            office_longitude = float(coordinates["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(office_latitude) or not math.isfinite(office_longitude):
            continue
        distance = _distance_km(latitude, longitude, office_latitude, office_longitude)
        if distance > SEARCH_RADIUS_METERS / 1000:
            continue

        street = " ".join(
            part for part in (tags.get("addr:housenumber"), tags.get("addr:street")) if part
        )
        address = tags.get("addr:full") or ", ".join(
            part
            for part in (
                street,
                tags.get("addr:suburb"),
                tags.get("addr:city") or tags.get("addr:town") or tags.get("addr:village"),
                tags.get("addr:postcode"),
            )
            if part
        )
        osm_id = element.get("id")
        offices.append(
            {
                "name": tags.get("name") or "Veterinary office",
                "address": address or "Address not listed",
                "phone": tags.get("phone") or tags.get("contact:phone"),
                "distance_km": distance,
                "latitude": office_latitude,
                "longitude": office_longitude,
                "map_url": (
                    f"https://www.openstreetmap.org/?mlat={office_latitude}"
                    f"&mlon={office_longitude}#map=17/{office_latitude}/{office_longitude}"
                ),
                "osm_url": (
                    f"https://www.openstreetmap.org/{element.get('type')}/{osm_id}"
                    if osm_id is not None and element.get("type")
                    else None
                ),
            }
        )

    return {
        "area": str(geocoded[0].get("display_name") or location),
        "offices": sorted(offices, key=lambda office: office["distance_km"])[:MAX_RESULTS],
    }
