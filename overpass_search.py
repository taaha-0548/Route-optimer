"""
Overpass API integration for real-time location search in Karachi
Uses Overpass QL queries to fetch live data from OpenStreetMap
"""

import requests
import json
import time
from typing import List, Dict, Optional

# Karachi boundaries (south, west, north, east format for bbox)
KARACHI_BOUNDS = {
    'south': 24.70,
    'north': 25.45,
    'west': 66.65,
    'east': 67.30
}

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
DEFAULT_TIMEOUT = 30

class OverpassLocations:
    """Query locations from OpenStreetMap using Overpass API with QL"""
    
    def __init__(self, timeout=DEFAULT_TIMEOUT):
        self.timeout = timeout
        self.last_query_time = 0
        self.overpass_url = OVERPASS_URL
    
    def _rate_limit(self):
        """Rate limiting to avoid hitting Overpass API limits (1 request per second)"""
        elapsed = time.time() - self.last_query_time
        if elapsed < 1:
            time.sleep(1 - elapsed)
        self.last_query_time = time.time()
    
    def _bbox_str(self) -> str:
        """Build bbox string for Overpass: (south, west, north, east)"""
        b = KARACHI_BOUNDS
        return f"({b['south']},{b['west']},{b['north']},{b['east']})"
    
    def _execute_query(self, query_str: str) -> List[Dict]:
        """Execute Overpass QL query and parse results"""
        self._rate_limit()
        
        try:
            # Show full query for debugging (first 150 chars)
            query_display = query_str.replace('\n', ' ')[:150]
            print(f"[Overpass] Query: {query_display}...", flush=True)
            
            response = requests.post(
                OVERPASS_URL,
                data=query_str,
                timeout=self.timeout,
                headers={'User-Agent': 'RouteOptimizer/1.0'}
            )
            response.raise_for_status()
            
            data = response.json()
            locations = []
            
            for element in data.get('elements', []):
                location = self._parse_element(element)
                if location:
                    locations.append(location)
            
            print(f"[Overpass] Found {len(locations)} results", flush=True)
            return locations
            
        except requests.exceptions.Timeout:
            print("[Overpass] Timeout - try again later")
            return []
        except requests.exceptions.RequestException as e:
            print(f"[Overpass] Request error: {e}")
            return []
        except json.JSONDecodeError:
            print("[Overpass] Invalid JSON response")
            return []
        except Exception as e:
            print(f"[Overpass] Error: {e}")
            return []
    
    def _parse_element(self, element: Dict) -> Optional[Dict]:
        """Parse OSM element into location dict"""
        try:
            tags = element.get('tags', {})
            
            # Skip if no name
            if 'name' not in tags:
                return None
            
            # Get coordinates
            if 'center' in element:
                lat = element['center'].get('lat')
                lon = element['center'].get('lon')
            elif element.get('type') == 'node':
                lat = element.get('lat')
                lon = element.get('lon')
            else:
                return None
            
            if not lat or not lon:
                return None
            
            # Extract type and keywords
            keywords = []
            location_type = 'poi'
            
            # Priority order for type detection
            type_hierarchy = ['amenity', 'shop', 'tourism', 'leisure', 'place', 'office', 
                             'building', 'historic', 'healthcare', 'man_made', 'natural']
            
            for field in type_hierarchy:
                if field in tags:
                    value = tags[field]
                    keywords.append(value)
                    if location_type == 'poi':
                        location_type = value
                    break
            
            # Additional descriptive fields
            extra_fields = ['brand', 'operator', 'cuisine', 'sport', 'religion', 'denomination']
            for field in extra_fields:
                if field in tags:
                    value = tags[field]
                    if field == 'cuisine':
                        keywords.extend(value.split(';'))
                    else:
                        keywords.append(value)
            
            # Build address
            address_parts = []
            for field in ['addr:street', 'addr:housenumber', 'addr:suburb', 'addr:neighbourhood']:
                if field in tags:
                    address_parts.append(tags[field])
            
            location = {
                'name': tags['name'],
                'latitude': round(lat, 6),
                'longitude': round(lon, 6),
                'type': location_type,
                'keywords': list(set([k.strip() for k in keywords if k and len(k.strip()) > 0])),
                'address': ', '.join(address_parts) if address_parts else None,
                'phone': tags.get('phone'),
                'website': tags.get('website'),
                'opening_hours': tags.get('opening_hours'),
                'osm_id': element.get('id'),
                'osm_type': element.get('type')
            }
            
            return location
            
        except Exception as e:
            print(f"[Overpass] Error parsing element: {e}")
            return None
    
    def search_by_name(self, name_query: str, limit: int = 15) -> List[Dict]:
        """
        Search locations by name using prefix match (starts with)
        
        Example: search_by_name("hospital", limit=10)
        Returns only names that START with "hospital"
        """
        pattern = name_query.strip().lower()
        bbox = self._bbox_str()
        # Prefix match: ["name"~"^pattern.*", i] means starts with pattern (case-insensitive)
        # ^ = start of string, .* = any characters after
        query = f'[out:json][timeout:25];(node["name"~"^{pattern}.*", i]{bbox};way["name"~"^{pattern}.*", i]{bbox};);out center;'
        
        results = self._execute_query(query)
        return results[:limit]
    
    def search_by_amenity(self, amenity_type: str, limit: int = 15) -> List[Dict]:
        """
        Search by amenity type
        
        Examples:
            - search_by_amenity("restaurant")
            - search_by_amenity("hospital")
            - search_by_amenity("school")
        """
        bbox = self._bbox_str()
        query = f'[out:json][timeout:25];(node["amenity"="{amenity_type}"]{bbox};way["amenity"="{amenity_type}"]{bbox};);out center;'
        
        results = self._execute_query(query)
        return results[:limit]
    
    def search_by_shop(self, shop_type: str, limit: int = 15) -> List[Dict]:
        """
        Search by shop type
        
        Examples:
            - search_by_shop("supermarket")
            - search_by_shop("pharmacy")
            - search_by_shop("clothes")
        """
        bbox = self._bbox_str()
        query = f'[out:json][timeout:25];(node["shop"="{shop_type}"]{bbox};way["shop"="{shop_type}"]{bbox};);out center;'
        
        results = self._execute_query(query)
        return results[:limit]
    
    def search_by_tourism(self, tourism_type: str, limit: int = 15) -> List[Dict]:
        """
        Search by tourism/landmark type
        
        Examples:
            - search_by_tourism("museum")
            - search_by_tourism("hotel")
            - search_by_tourism("attraction")
        """
        bbox = self._bbox_str()
        query = f'[out:json][timeout:25];(node["tourism"="{tourism_type}"]{bbox};way["tourism"="{tourism_type}"]{bbox};);out center;'
        
        results = self._execute_query(query)
        return results[:limit]
    
    def search_nearby(self, lat: float, lon: float, radius_m: int = 500, 
                     limit: int = 15) -> List[Dict]:
        """
        Search for named locations near coordinates
        
        Example: search_nearby(24.8, 67.0, radius_m=1000)
        """
        query = f'[out:json][timeout:25];(node["name"](around:{radius_m},{lat},{lon});way["name"](around:{radius_m},{lat},{lon}););out center;'
        
        results = self._execute_query(query)
        return results[:limit]
    
    def smart_search(self, query_str: str, limit: int = 15) -> List[Dict]:
        """
        Smart search - tries ONE search strategy based on the query
        This avoids multiple API calls and rate limiting
        
        Priority:
        1. Name search (always try first - most general)
        2. If name returns results, return them
        3. If name returns nothing, try amenity as fallback
        """
        query_clean = query_str.lower().strip()
        
        # Try name search first (catches hospitals, restaurants, places, landmarks, etc.)
        print(f"[Overpass] Searching by name: '{query_clean}'", flush=True)
        results = self.search_by_name(query_clean, limit=limit)
        
        if results:
            print(f"[Overpass] Got {len(results)} results from name search", flush=True)
            return results
        
        # Only if name search returns nothing, try amenity as fallback
        print(f"[Overpass] Name search empty, trying amenity fallback...", flush=True)
        self._rate_limit()  # Wait 1 second before next API call
        
        results = self.search_by_amenity(query_clean, limit=limit)
        if results:
            print(f"[Overpass] Got {len(results)} results from amenity search", flush=True)
            return results
        
        print(f"[Overpass] No results found for '{query_clean}'", flush=True)
        return []


# Test the integration
if __name__ == "__main__":
    overpass = OverpassLocations()
    
    print("=" * 70)
    print("OVERPASS API LOCATION SEARCH TEST")
    print("=" * 70)
    
    # Test 1: Search by name
    print("\n1. Searching for 'hospital' by name:")
    results = overpass.search_by_name("hospital", limit=5)
    for loc in results[:5]:
        print(f"   - {loc['name']} ({loc['type']}) @ {loc['latitude']}, {loc['longitude']}")
    
    # Test 2: Search by amenity
    print("\n2. Searching for restaurants (amenity=restaurant):")
    results = overpass.search_by_amenity("restaurant", limit=5)
    for loc in results[:5]:
        print(f"   - {loc['name']} @ {loc['latitude']}, {loc['longitude']}")
    
    # Test 3: Search nearby
    print("\n3. Searching nearby Clifton Beach (within 500m):")
    results = overpass.search_nearby(24.775, 66.995, radius_m=500, limit=5)
    for loc in results[:5]:
        print(f"   - {loc['name']} ({loc['type']}) @ {loc['latitude']}, {loc['longitude']}")
    
    print("\n" + "=" * 70)
