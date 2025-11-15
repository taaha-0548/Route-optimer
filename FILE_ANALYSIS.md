# Complete File-by-File Analysis

## 📁 Project Structure Overview

```
gt project/
├── app.py                      ← Web server & main entry point
├── overpass_search.py          ← Location search API integration
├── data/
│   └── karachi-extract.osm     ← OSM road network (233k nodes, 538k edges)
├── models/
│   └── karachi_ml_model.pkl    ← Pre-trained Random Forest model
├── src/
│   ├── __init__.py             ← Package exports
│   ├── graph.py                ← Graph data structure & Dijkstra
│   └── ml_model.py             ← ML model training & prediction
├── templates/
│   └── index.html              ← Web UI (Leaflet map)
├── requirements.txt            ← Python dependencies
└── PROJECT_WORKING.md          ← System documentation
```

---

## 🔴 app.py - Web Server & Main Entry Point

**Purpose:** Flask web server that serves the UI and handles route calculations

**File Size:** ~453 lines

### Key Sections:

#### 1. **Initialization (Lines 1-30)**
```python
from flask import Flask, render_template, request, jsonify
import sys, os, json, math, joblib
from src.graph import RoadNetwork
from src.ml_model import TravelTimePredictionModel
from overpass_search import OverpassLocations

app = Flask(__name__)
KARACHI_CENTER = [24.8607, 67.0011]
KARACHI_BOUNDS = { 'north': 24.95, ... }
```
- Imports all dependencies
- Sets up Flask application
- Defines Karachi geographic boundaries

#### 2. **Graph Loading (Lines 45-160)**
```python
def init_graph_and_model():
    # Load OSM file using osmium library
    # Parse 233,254 nodes and 538,484 ways
    # Build RoadNetwork with edges
    # Load pre-trained ML model
```

**How it works:**
1. Reads `karachi-extract.osm` using osmium library
2. Extracts nodes (lat/lon) and ways (roads)
3. Filters to only nodes that are part of roads
4. Creates bidirectional edges for each road segment
5. Assigns road properties: speed, type (residential/primary/motorway), lanes
6. Loads ML model from `karachi_ml_model.pkl`

**Result:** Graph with 233,254 nodes and 538,484 edges ready for routing

#### 3. **Helper Functions (Lines 162-192)**
```python
def haversine_distance(lat1, lon1, lat2, lon2):
    # Calculate geodesic distance using Earth radius
    # Returns distance in meters
    # Used for finding closest nodes

def find_closest_node(lat, lon, search_radius_m=10000):
    # Iterate through all nodes
    # Find minimum distance within 10km radius
    # Returns (node_id, distance)
```

**Critical for:** Converting user coordinates to graph nodes

#### 4. **Routes**

**Route 1: GET `/` (Line 196)**
```python
@app.route('/')
def index():
    return render_template('index.html', center=KARACHI_CENTER)
```
- Serves the main interactive map UI
- Sends center coordinates to frontend

---

**Route 2: POST `/api/route` (Lines 202-360)**

**THE MAIN ROUTING ENDPOINT**

```python
@app.route('/api/route', methods=['POST'])
def get_route():
    # 1. Parse JSON: start_lat, start_lon, end_lat, end_lon, use_ml
    # 2. Find closest nodes in graph
    # 3. Call graph.dijkstra(start_node, end_node)
    # 4. If use_ml=True:
    #    a. Get all edges
    #    b. Call ml_model.predict_batch() on each edge
    #    c. Update edge weights with ML predictions
    #    d. Call dijkstra again with new weights
    # 5. Convert node paths to lat/lon coordinates
    # 6. Return JSON with both routes
```

**Request JSON:**
```json
{
    "start_lat": 24.851,
    "start_lon": 67.012,
    "end_lat": 24.852,
    "end_lon": 67.160,
    "use_ml": true
}
```

**Response JSON:**
```json
{
    "success": true,
    "baseline": {
        "path": [[24.851, 67.012], [24.852, 67.013], ...],
        "time_s": 2100,
        "time_m": 35.0,
        "distance_m": 18500,
        "distance_km": 18.5,
        "nodes": 156
    },
    "optimized": {
        "path": [[24.851, 67.012], [24.851, 67.015], ...],
        "time_s": 1926,
        "time_m": 32.1,
        "distance_m": 19200,
        "distance_km": 19.2,
        "nodes": 168,
        "improvement_pct": 8.8
    }
}
```

**How it Works:**

```
User clicks "Calculate Route"
        ↓
Frontend POSTs /api/route with start/end coordinates
        ↓
Backend finds closest nodes (within 10km)
        ↓
Dijkstra runs on baseline graph
        ├─ Returns path + travel time + distance
        ↓
IF use_ml=True:
    ├─ Extract all 538k edges with features
    ├─ ML model.predict_batch() on each
    ├─ Update edge weights with ML predictions
    ├─ Run Dijkstra again with new weights
    └─ Returns optimized path + time + distance
        ↓
Calculate improvement %: (baseline_time - optimized_time) / baseline_time * 100
        ↓
Convert node IDs to lat/lon coordinates
        ↓
Return JSON with both paths
        ↓
Frontend renders blue line (baseline) + neon green dashed line (ML-optimized)
```

**Error Handling:**
- If start/end points are > 5km away from network → "too far" error
- If no path exists → "not connected" error
- If coordinates invalid → "invalid input" error

---

**Route 3: GET `/api/stats` (Lines 365-385)**
```python
@app.route('/api/stats')
def get_stats():
    return {
        'nodes': 233254,
        'edges': 538484,
        'avg_travel_time': 18.5,
        'center': KARACHI_CENTER,
        'bounds': KARACHI_BOUNDS,
        'model_loaded': True
    }
```
- Returns graph statistics for debugging
- Confirms model is loaded

---

**Route 4: GET `/api/locations` (Lines 388-392)**
```python
@app.route('/api/locations')
def get_locations():
    return jsonify([])  # Empty! Uses Overpass API instead
```
- Returns empty array (legacy endpoint)
- Kept for backwards compatibility

---

**Route 5: GET `/api/search-overpass` (Lines 395-423)**

**LOCATION SEARCH ENDPOINT**

```python
@app.route('/api/search-overpass', methods=['GET'])
def search_overpass():
    query = request.args.get('q', '').strip()  # Get search query
    limit = request.args.get('limit', 15)       # Get result limit
    
    overpass = OverpassLocations()
    results = overpass.smart_search(query, limit=limit)
    
    return jsonify(results)
```

**How it's used:**
1. User types "hospital" in search box
2. Frontend calls `/api/search-overpass?q=hospital&limit=15`
3. Backend calls `OverpassLocations().smart_search("hospital")`
4. Overpass API queries Karachi's OSM data in real-time
5. Returns 15 hospitals with coordinates
6. Frontend displays them in dropdown

**Response Example:**
```json
[
    {
        "name": "Agha Khan University Hospital",
        "latitude": 24.851,
        "longitude": 67.012,
        "type": "hospital",
        "keywords": ["hospital", "healthcare"],
        "address": "Stadium Road, Karachi",
        "phone": "+92-21-3493-0051",
        "website": "https://www.aku.edu/",
        "opening_hours": "24/7"
    },
    ...
]
```

---

**Route 6: Main Execution (Lines 426-435)**
```python
if __name__ == '__main__':
    print("Initializing application...")
    if init_graph_and_model():
        print("[OK] Application ready!")
        app.run(debug=True, port=5000)
```
- Loads graph and model on startup
- Starts Flask server on port 5000
- Sets debug mode for development

---

### 🔑 Key Data Flows in app.py

**Flow 1: Calculate Route**
```
POST /api/route
  ↓ Parse coordinates (start_lat, start_lon, end_lat, end_lon)
  ↓ find_closest_node(start_lat, start_lon) → start_node_id
  ↓ find_closest_node(end_lat, end_lon) → end_node_id
  ↓ graph.dijkstra(start_node_id, end_node_id)
  ↓ [if use_ml] Update edge weights with ML predictions
  ↓ [if use_ml] graph.dijkstra(start_node_id, end_node_id) again
  ↓ Convert path (node IDs) → coordinates
  ↓ Return JSON with both routes
```

**Flow 2: Search Locations**
```
GET /api/search-overpass?q=hospital
  ↓ OverpassLocations().smart_search("hospital")
  ↓ POST to Overpass API with QL query
  ↓ Parse JSON response
  ↓ Return list of hospitals with coordinates
```

---

## 🟢 src/graph.py - Graph Data Structure & Dijkstra Algorithm

**Purpose:** Represents road network as a weighted directed graph, implements Dijkstra's algorithm

**File Size:** ~280 lines

### Classes:

#### 1. **Edge Class (Lines 8-27)**
```python
@dataclass
class Edge:
    source: int              # From node ID
    target: int              # To node ID
    length_m: float          # Road length in meters
    speed_kmh: float         # Speed limit in km/h
    travel_time_s: float     # Calculated travel time in seconds
    road_type: str           # "residential", "primary", "motorway", etc.
    lanes: int               # Number of lanes
    max_speed: float         # Max speed in km/h
    
    def calculate_travel_time(self):
        # travel_time = distance / speed
        # travel_time_s = (length_m / 1000) / speed_kmh * 3600
```

**Example Edge:**
```python
Edge(
    source=101,
    target=102,
    length_m=450,          # 450 meter segment
    speed_kmh=50,          # Local road speed
    travel_time_s=32.4,    # 32.4 seconds to traverse
    road_type="residential",
    lanes=2,
    max_speed=50
)
```

---

#### 2. **Node Class (Lines 30-39)**
```python
@dataclass
class Node:
    node_id: int
    latitude: float
    longitude: float
    
    def __hash__(self):
        return hash(self.node_id)
    
    def __eq__(self, other):
        return self.node_id == other.node_id
```

**Simple:** Just stores location coordinates

---

#### 3. **RoadNetwork Class (Lines 42-316)**

**The main graph class**

##### Constructor (Lines 48-51)
```python
def __init__(self):
    self.nodes: Dict[int, Node] = {}                    # node_id → Node object
    self.edges: Dict[int, List[Edge]] = {}              # node_id → [outgoing edges]
    self.edge_lookup: Dict[Tuple[int, int], Edge] = {}  # (source, target) → Edge
```

**Data Structures:**
- `nodes`: Maps node ID to Node object (for quick lat/lon lookup)
- `edges`: Adjacency list (node → list of outgoing edges)
- `edge_lookup`: Direct edge lookup by (source, target) pair

---

##### add_node (Lines 53-58)
```python
def add_node(self, node_id: int, latitude: float, longitude: float):
    if node_id not in self.nodes:
        self.nodes[node_id] = Node(node_id, latitude, longitude)
        self.edges[node_id] = []
```

**Called by:** `app.py` during OSM parsing

**Example:**
```python
graph.add_node(101, 24.851, 67.012)  # Add node at these coordinates
```

---

##### add_edge (Lines 60-73)
```python
def add_edge(self, source: int, target: int, length_m: float, speed_kmh: float,
             road_type: str, lanes: int, max_speed: float):
    # Create Edge object
    edge = Edge(source, target, length_m, speed_kmh, 0.0, road_type, lanes, max_speed)
    edge.calculate_travel_time()  # Calculate: time = distance / speed
    
    # Add to adjacency list
    self.edges[source].append(edge)
    
    # Add to lookup
    self.edge_lookup[(source, target)] = edge
```

**Called by:** `app.py` for each road segment

**Example:**
```python
graph.add_edge(101, 102, length_m=450, speed_kmh=50, 
               road_type="residential", lanes=2, max_speed=50)
# This edge takes 32.4 seconds to traverse (450m at 50km/h)
```

---

##### dijkstra (Lines 105-157) **⭐ MAIN ALGORITHM**

```python
def dijkstra(self, source: int, destination: int) -> Tuple[List[int], float, float]:
    """
    Dijkstra's Shortest Path Algorithm
    Time Complexity: O((V + E) log V) where V=nodes, E=edges
    For our graph: ~1.2 seconds average
    """
    
    # Initialize distances
    distances = {node_id: float('inf') for node_id in self.nodes}
    distances[source] = 0.0
    parents = {node_id: None for node_id in self.nodes}
    
    # Priority queue: (distance, node_id)
    pq = [(0.0, source)]
    visited = set()
    
    while pq:
        current_dist, current_node = heapq.heappop(pq)  # Get minimum distance node
        
        if current_node in visited:
            continue
        visited.add(current_node)
        
        # Early termination if we reached destination
        if current_node == destination:
            break
        
        # Relax edges: check if going through current_node is shorter
        for neighbor, edge_weight in self.get_neighbors(current_node):
            if neighbor not in visited:
                new_dist = current_dist + edge_weight
                if new_dist < distances[neighbor]:
                    distances[neighbor] = new_dist
                    parents[neighbor] = current_node
                    heapq.heappush(pq, (new_dist, neighbor))
    
    # Reconstruct path by following parent pointers
    if distances[destination] == float('inf'):
        return None, float('inf'), 0.0
    
    path = []
    current = destination
    while current is not None:
        path.append(current)
        current = parents[current]
    path.reverse()
    
    # Calculate total distance
    total_distance = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        total_distance += self.edge_lookup[(u, v)].length_m
    
    return path, distances[destination], total_distance
```

**How It Works (Hospital → Airport Example):**

```
Start: Node 101 (Hospital at 24.851, 67.012)
Goal: Node 250 (Airport at 24.852, 67.160)

Initialization:
├─ distances[101] = 0       ← Starting point
├─ distances[other] = ∞     ← Unknown yet
├─ pq = [(0, 101)]          ← Priority queue with start
└─ visited = {}             ← No visited nodes yet

Step 1: Pop (0, 101)
├─ Mark 101 as visited
├─ Check neighbors: [102→32.4s, 103→45.2s, 105→28.1s]
├─ Update distances[102]=32.4, distances[103]=45.2, distances[105]=28.1
├─ Push to pq: (32.4, 102), (45.2, 103), (28.1, 105)

Step 2: Pop (28.1, 105)
├─ Mark 105 as visited
├─ Check neighbors: [101→visited, 106→15.3s]
├─ Update distances[106]=28.1+15.3=43.4
├─ Push (43.4, 106)

... continue expanding until destination reached ...

Step N: Pop (1926, 250)
├─ current_node = 250 = destination → STOP!
├─ Path found: [101, 105, 106, ..., 250]
├─ Total time: 1926 seconds (32.1 minutes)
└─ Total distance: 19,200 meters (19.2 km)
```

**Output:**
```python
path = [101, 105, 106, 112, ..., 250]  # Node sequence
time_s = 1926.0                         # Total seconds
distance_m = 19200.0                    # Total meters
```

---

##### update_edge_weight (Lines 159-164)
```python
def update_edge_weight(self, source: int, target: int, new_travel_time_s: float):
    """Update edge weight (used by ML to modify predictions)"""
    key = (source, target)
    if key in self.edge_lookup:
        self.edge_lookup[key].travel_time_s = new_travel_time_s
```

**Used by:** `app.py` when applying ML predictions
- ML model predicts new travel times
- This function updates the graph
- Dijkstra runs again with ML-predicted weights

---

##### Utility Methods

```python
def get_neighbors(self, node_id: int) -> List[Tuple[int, float]]:
    """Get outgoing edges and weights: [(target_node, travel_time), ...]"""
    return [(edge.target, edge.travel_time_s) for edge in self.edges[node_id]]

def get_all_edges(self) -> List[Edge]:
    """Get all 538,484 edges"""
    return [edge for edge_list in self.edges.values() for edge in edge_list]

def get_node_count(self) -> int:
    """Returns 233,254"""
    return len(self.nodes)

def get_edge_count(self) -> int:
    """Returns 538,484"""
    return len(self.edge_lookup)
```

---

## 🔵 src/ml_model.py - Machine Learning Model

**Purpose:** Trains Random Forest model on edge data, predicts optimized travel times

**File Size:** ~230 lines

### Main Class: TravelTimePredictionModel

#### Constructor (Lines 13-21)
```python
def __init__(self, model_path: str = None):
    self.model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    self.scaler = StandardScaler()      # Feature normalization
    self.model_path = model_path
    self.is_trained = False
    self.feature_names = ['length_m', 'speed_kmh', 'lanes', 'max_speed', 'road_type_encoded']
```

**Components:**
- `RandomForestRegressor(100)` - 100 decision trees
- `StandardScaler()` - Normalizes features to mean=0, std=1
- `is_trained` - Flag to ensure model is trained before prediction

---

#### prepare_features (Lines 23-62)
```python
def prepare_features(self, edges: List[Dict]) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Convert edge data to feature matrix and targets
    
    Input edges:
    [
        {'length_m': 450, 'speed_kmh': 50, 'lanes': 2, 'road_type': 'residential', 'travel_time_s': 32.4},
        {'length_m': 800, 'speed_kmh': 80, 'lanes': 3, 'road_type': 'primary', 'travel_time_s': 36.0},
        ...
    ]
    
    Output:
    X = np.array([
        [450, 50, 2, 50, 0],      # Edge 1 features (road_type encoded as 0)
        [800, 80, 3, 80, 1],      # Edge 2 features (road_type encoded as 1)
        ...
    ])  Shape: (289992, 5)
    
    y = np.array([32.4, 36.0, ...])  Shape: (289992,)
    """
```

**Feature Encoding:**
```python
# Road type mapping
road_type_map = {
    'residential': 0,
    'primary': 1,
    'motorway': 2,
    'secondary': 3,
    ...
}
```

---

#### train (Lines 64-104)
```python
def train(self, edges: List[Dict], test_size: float = 0.2) -> Dict:
    """
    Train Random Forest on edge data
    
    Process:
    1. Prepare features and targets
    2. Split: 80% training, 20% test
    3. Scale features (normalize)
    4. Train 100 decision trees
    5. Evaluate on test set
    6. Return metrics
    """
    
    X, y, self.road_type_map = self.prepare_features(edges)
    
    # 80-20 split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    # Normalize features
    X_train_scaled = self.scaler.fit_transform(X_train)    # Learn on training
    X_test_scaled = self.scaler.transform(X_test)          # Apply to test
    
    # Train
    self.model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred_train = self.model.predict(X_train_scaled)
    y_pred_test = self.model.predict(X_test_scaled)
    
    return {
        'train_mse': mean_squared_error(y_train, y_pred_train),
        'test_mse': mean_squared_error(y_test, y_pred_test),
        'train_r2': r2_score(y_train, y_pred_train),
        'test_r2': r2_score(y_test, y_pred_test),  # Should be ~0.9994
        'n_samples': len(X),
        'n_train': len(X_train),
        'n_test': len(X_test)
    }
```

**Expected Output (from real training):**
```python
{
    'train_mse': 0.12,
    'test_mse': 0.10,
    'train_r2': 0.9995,      # 99.95% accuracy
    'test_r2': 0.9994,       # 99.94% accuracy (actual!)
    'n_samples': 289992,
    'n_train': 231993,
    'n_test': 57999
}
```

---

#### predict (Lines 106-131)
```python
def predict(self, edge_features: Dict) -> float:
    """
    Predict travel time for ONE edge
    
    Input:
    {
        'length_m': 450,
        'speed_kmh': 50,
        'lanes': 2,
        'max_speed': 50,
        'road_type': 'residential'
    }
    
    Process:
    1. One-hot encode road_type
    2. Create feature vector [450, 50, 2, 50, 0]
    3. Normalize features
    4. Feed to Random Forest
    5. Return prediction
    
    Output: 32.4 (predicted seconds)
    """
```

**Used by:** `app.py` in `/api/route` endpoint (called on thousands of edges)

---

#### predict_batch (Lines 133-150)
```python
def predict_batch(self, edges: List[Dict]) -> List[float]:
    """
    Predict travel times for MANY edges (vectorized)
    
    Input: List of 538,484 edge dictionaries
    Output: List of 538,484 predictions
    
    Much faster than calling predict() 538k times!
    Vectorized operations in NumPy/scikit-learn
    """
```

**Used by:** `app.py` when calculating ML-optimized route
- Called once per route calculation
- Processes all 538,484 edges at once
- Returns predictions in seconds

---

#### save/load (Lines 152-169)
```python
def save(self, model_path: str):
    """Serialize trained model to pickle file"""
    joblib.dump(self, model_path)
    # Saves: model (100 trees), scaler, road_type_map, is_trained flag

def load(self, model_path: str):
    """Load pre-trained model from pickle file"""
    loaded_model = joblib.load(model_path)
    self.__dict__.update(loaded_model.__dict__)
    self.is_trained = True
```

**Used by:** `app.py` at startup to load `models/karachi_ml_model.pkl`

---

## 🟡 overpass_search.py - Location Search API

**Purpose:** Query OpenStreetMap locations in real-time using Overpass API

**File Size:** ~320 lines

### Main Class: OverpassLocations

#### Constants (Lines 7-17)
```python
KARACHI_BOUNDS = {
    'south': 24.70,
    'north': 25.45,
    'west': 66.65,
    'east': 67.30
}

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
DEFAULT_TIMEOUT = 30
```

**Bounds:** Define Karachi region for all queries

---

#### Constructor (Lines 19-24)
```python
def __init__(self, timeout=DEFAULT_TIMEOUT):
    self.timeout = timeout              # 30 seconds per request
    self.last_query_time = 0            # For rate limiting
    self.overpass_url = OVERPASS_URL
```

---

#### _rate_limit (Lines 26-31)
```python
def _rate_limit(self):
    """Enforce 1 request per second to Overpass API"""
    elapsed = time.time() - self.last_query_time
    if elapsed < 1:
        time.sleep(1 - elapsed)
    self.last_query_time = time.time()
```

**Why:** Prevents hitting Overpass API rate limits (429 errors)

---

#### _bbox_str (Lines 33-36)
```python
def _bbox_str(self) -> str:
    """Build Overpass QL bbox format: (south, west, north, east)"""
    return f"({b['south']},{b['west']},{b['north']},{b['east']})"
    # Returns: "(24.70,66.65,25.45,67.30)"
```

---

#### _execute_query (Lines 38-73)
```python
def _execute_query(self, query_str: str) -> List[Dict]:
    """
    Execute Overpass QL query and parse results
    
    Example query:
    [out:json][timeout:25];
    (
        node["name"~"^hospital.*", i](24.70,66.65,25.45,67.30);
        way["name"~"^hospital.*", i](24.70,66.65,25.45,67.30);
    );
    out center;
    """
    
    self._rate_limit()  # Wait if needed
    
    response = requests.post(OVERPASS_URL, data=query_str, timeout=30)
    response.raise_for_status()
    
    data = response.json()
    locations = []
    
    for element in data.get('elements', []):
        location = self._parse_element(element)
        if location:
            locations.append(location)
    
    return locations
```

**Overpass QL Breakdown:**
```
[out:json]                      ← Output format
[timeout:25]                    ← 25 second timeout
node["name"~"^pattern.*", i]    ← Query nodes with name starting with pattern
way["name"~"^pattern.*", i]     ← Query ways with name starting with pattern
(24.70,66.65,25.45,67.30)       ← Bounding box (Karachi)
out center                      ← Return center coordinates for ways
```

---

#### _parse_element (Lines 75-133)
```python
def _parse_element(self, element: Dict) -> Optional[Dict]:
    """
    Convert OSM node/way to location dict
    
    Input OSM element:
    {
        "id": 123456,
        "type": "node",
        "lat": 24.851,
        "lon": 67.012,
        "tags": {
            "name": "Agha Khan University Hospital",
            "amenity": "hospital",
            "phone": "+92-21-3493-0051",
            "website": "https://www.aku.edu/",
            "opening_hours": "24/7"
        }
    }
    
    Output location dict:
    {
        "name": "Agha Khan University Hospital",
        "latitude": 24.851,
        "longitude": 67.012,
        "type": "hospital",
        "keywords": ["hospital", "healthcare"],
        "address": "Stadium Road, Karachi",
        "phone": "+92-21-3493-0051",
        "website": "https://www.aku.edu/",
        "opening_hours": "24/7",
        "osm_id": 123456,
        "osm_type": "node"
    }
    """
```

**Key Logic:**
1. Skip if no name tag
2. Extract coordinates (for nodes: lat/lon, for ways: center point)
3. Determine type from hierarchy: amenity → shop → tourism → leisure
4. Extract keywords and address
5. Return standardized location dict

---

#### Search Methods

**search_by_name (Lines 135-149)**
```python
def search_by_name(self, name_query: str, limit: int = 15) -> List[Dict]:
    """
    Search by name with prefix matching
    
    Overpass QL:
    ["name"~"^hospital.*", i]
    
    ^       = Start of string
    .*      = Any characters after
    i       = Case insensitive
    
    Result: Only names starting with "hospital"
    """
    pattern = name_query.strip().lower()
    query = f'[out:json][timeout:25];(node["name"~"^{pattern}.*", i]{bbox};way["name"~"^{pattern}.*", i]{bbox};);out center;'
    return self._execute_query(query)[:limit]
```

**Used by:** Frontend search when typing location name

---

**search_by_amenity (Lines 151-165)**
```python
def search_by_amenity(self, amenity_type: str, limit: int = 15) -> List[Dict]:
    """
    Search by amenity type (exact match)
    
    Examples:
    - "restaurant"
    - "hospital"
    - "school"
    - "bank"
    
    Overpass QL:
    ["amenity"="restaurant"]
    """
    query = f'[out:json][timeout:25];(node["amenity"="{amenity_type}"]{bbox};way["amenity"="{amenity_type}"]{bbox};);out center;'
    return self._execute_query(query)[:limit]
```

**Used by:** smart_search as fallback if name search returns nothing

---

**search_by_shop / search_by_tourism (Lines 167-191)**
```python
Similar to search_by_amenity, but for shop= and tourism= tags
```

---

**search_nearby (Lines 193-205)**
```python
def search_nearby(self, lat: float, lon: float, radius_m: int = 500) -> List[Dict]:
    """
    Search for named locations within radius of coordinates
    
    Overpass QL:
    ["name"](around:500,24.8,67.0)
    
    around:500 = 500 meter radius
    24.8,67.0  = Center coordinates
    """
    query = f'[out:json][timeout:25];(node["name"](around:{radius_m},{lat},{lon});way["name"](around:{radius_m},{lat},{lon}););out center;'
    return self._execute_query(query)[:limit]
```

**Use case:** Find locations near current position

---

#### smart_search (Lines 207-239) **⭐ KEY METHOD**

```python
def smart_search(self, query_str: str, limit: int = 15) -> List[Dict]:
    """
    Smart search with single API call strategy
    
    Priority:
    1. Try name search (catches most queries)
    2. If returns 0 results, try amenity as fallback
    
    Avoids 4 API calls per search (was: name → amenity → shop → tourism)
    """
    query_clean = query_str.lower().strip()
    
    # Try name first
    print(f"[Overpass] Searching by name: '{query_clean}'")
    results = self.search_by_name(query_clean, limit=limit)
    
    if results:
        return results
    
    # Only if name empty, try amenity
    print(f"[Overpass] Name empty, trying amenity...")
    self._rate_limit()  # Wait 1 second
    
    results = self.search_by_amenity(query_clean, limit=limit)
    return results
```

**Example Flows:**

```
User types "hospital":
├─ smart_search("hospital")
├─ search_by_name("hospital") → Returns 15 hospitals
└─ Return immediately (no fallback needed)

User types "fast":
├─ smart_search("fast")
├─ search_by_name("fast") → Returns 0 results
├─ Wait 1 second (rate limit)
├─ search_by_amenity("fast") → Returns 0 (no amenity called "fast")
└─ Return empty array
```

---

## 📝 src/__init__.py - Package Exports

**Purpose:** Define what gets imported when someone does `from src import ...`

**File Size:** ~10 lines

```python
from .graph import RoadNetwork, Node, Edge
from .ml_model import TravelTimePredictionModel

__all__ = [
    'RoadNetwork',
    'Node',
    'Edge',
    'TravelTimePredictionModel'
]
```

**Usage:**
```python
# Instead of: from src.graph import RoadNetwork
# You can do: from src import RoadNetwork
```

---

## 📊 Interaction Flow Diagram

```
User opens browser
    ↓
GET / → app.py serves index.html (Leaflet map)
    ↓
User types location in search box
    ↓
Frontend calls GET /api/search-overpass?q="hospital"
    ↓
app.py calls OverpassLocations().smart_search("hospital")
    ↓
smart_search queries Overpass API (real-time from OpenStreetMap)
    ↓
Returns: [{"name": "Agha Khan Hospital", "latitude": 24.851, ...}, ...]
    ↓
Frontend displays hospitals in dropdown
    ↓
User clicks on hospital marker → Zooms to it (level 15)
    ↓
User selects destination (same process)
    ↓
User clicks "Calculate Route"
    ↓
Frontend POSTs to POST /api/route
    {
        "start_lat": 24.851,
        "start_lon": 67.012,
        "end_lat": 24.852,
        "end_lon": 67.160,
        "use_ml": true
    }
    ↓
app.py:
├─ Finds start/end nodes (closest in graph)
├─ Calls graph.dijkstra(start_node, end_node)
├─ Gets baseline route + time + distance
├─ Calls ml_model.predict_batch(all_edges)
├─ Updates edge weights with ML predictions
├─ Calls graph.dijkstra() again with new weights
├─ Gets optimized route
├─ Calculates improvement %
└─ Returns JSON with both routes
    ↓
Frontend:
├─ Draws blue polyline (baseline)
├─ Draws neon green dashed polyline (ML-optimized)
├─ Shows statistics (distance, time, improvement %)
└─ Zooms to fit both start and end points
```

---

## 🎯 Summary: File Responsibilities

| File | Responsibility | Key Methods | Lines |
|------|-----------------|-------------|-------|
| **app.py** | Web server, routing API, graph loading | `init_graph_and_model()`, `/api/route`, `/api/search-overpass` | 453 |
| **src/graph.py** | Road network graph, Dijkstra algorithm | `dijkstra()`, `add_edge()`, `get_neighbors()` | 280 |
| **src/ml_model.py** | ML training and predictions | `train()`, `predict()`, `predict_batch()` | 230 |
| **overpass_search.py** | Real-time location search | `smart_search()`, `search_by_name()` | 320 |
| **src/__init__.py** | Package exports | (imports other modules) | 10 |

---

## 📈 Data Flow Summary

```
OSM Data (karachi-extract.osm)
    ↓ [osmium parser in app.py]
    ↓ 233,254 nodes + 538,484 edges
    ↓
RoadNetwork Graph (src/graph.py)
    ├─ Dijkstra finds baseline routes
    └─ Speed: ~1.2 seconds
    ↓
ML Model (src/ml_model.pkl)
    ├─ Predicts travel times for 538k edges
    └─ Speed: ~50ms
    ↓
Overpass API Integration (overpass_search.py)
    ├─ Real-time location search
    └─ Speed: ~0.5-2 seconds (depends on result count)
    ↓
Frontend (index.html)
    └─ Visualizes routes on Leaflet map
```

