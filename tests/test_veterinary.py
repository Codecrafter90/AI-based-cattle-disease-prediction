import unittest
from unittest.mock import patch

from src.veterinary import (
    LocationNotFoundError,
    find_veterinary_offices,
)


class FindVeterinaryOfficesTests(unittest.TestCase):
    @patch("src.veterinary._request_json")
    def test_returns_nearest_listings_with_contact_and_map_data(self, request_json):
        request_json.side_effect = [
            [{"lat": "12.0", "lon": "77.0"}],
            {
                "elements": [
                    {
                        "type": "node",
                        "id": 2,
                        "lat": 12.1,
                        "lon": 77.0,
                        "tags": {
                            "amenity": "veterinary",
                            "name": "Far Vet",
                            "phone": "+91 123",
                        },
                    },
                    {
                        "type": "way",
                        "id": 3,
                        "center": {"lat": 12.01, "lon": 77.0},
                        "tags": {
                            "amenity": "veterinary",
                            "name": "Near Vet",
                            "contact:phone": "+91 456",
                            "addr:street": "Farm Road",
                            "addr:city": "Example Town",
                        },
                    },
                    {
                        "type": "node",
                        "id": 4,
                        "lat": 12.3,
                        "lon": 77.0,
                        "tags": {"amenity": "veterinary", "name": "Outside search radius"},
                    },
                    {
                        "type": "node",
                        "id": 5,
                        "lat": 12.02,
                        "lon": 77.0,
                        "tags": {"amenity": "veterinary", "name": "No phone listed"},
                    },
                ]
            },
        ]

        offices = find_veterinary_offices("Example Town")

        self.assertEqual(offices["area"], "Example Town")
        listings = offices["offices"]
        self.assertEqual(
            [office["name"] for office in listings],
            ["Near Vet", "No phone listed", "Far Vet"],
        )
        self.assertEqual(listings[0]["phone"], "+91 456")
        self.assertEqual(listings[0]["address"], "Farm Road, Example Town")
        self.assertIn("/way/3", listings[0]["osm_url"])
        self.assertAlmostEqual(listings[0]["distance_km"], 1.11, places=1)
        self.assertIsNone(listings[1]["phone"])
        self.assertEqual(len(listings), 3)
        self.assertEqual(request_json.call_count, 2)

    @patch("src.veterinary._request_json", return_value=[])
    def test_raises_when_location_is_not_found(self, _request_json):
        with self.assertRaises(LocationNotFoundError):
            find_veterinary_offices("Unknown place")

    @patch("src.veterinary._request_json")
    def test_rejects_empty_location_without_network_request(self, request_json):
        with self.assertRaises(ValueError):
            find_veterinary_offices("  ")
        request_json.assert_not_called()


if __name__ == "__main__":
    unittest.main()
