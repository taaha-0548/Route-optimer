"""
Web UI for Routing Optimization System
Flask-based web application for interactive route visualization
"""

from flask import Flask, render_template, request, jsonify
import os
import sys
import json
import math
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.graph import RoadNetwork
from src.ml_model import TravelTimePredictionModel

# Try to import Overpass, if it fails, create a fallback
try:
    from overpass_search import OverpassLocations
    OVERPASS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Overpass integration not available: {e}")
    OVERPASS_AVAILABLE = False
    OverpassLocations = None

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Global variables for graph and model
graph = None
ml_model = None
nodes_coords = {}  # node_id -> (lat, lon)
closest_nodes = {}  # Cache for closest node lookups

# Karachi bounds
KARACHI_BOUNDS = {
    'north': 24.95,
    'south': 24.70,
    'east': 67.30,
    'west': 66.75
}

KARACHI_CENTER = [24.8607, 67.0011]


def init_graph_and_model():
    """Load graph and model on startup."""
    global graph, ml_model, nodes_coords
    
    print("Loading Karachi network...")
    
    # Load graph from OSM file
    try:
        import osmium
        import math
        
        osm_file = os.path.join('data', 'karachi-extract.osm')
        
        if not os.path.exists(osm_file):
            print(f"OSM file not found: {osm_file}")
            return False
        
        # Parse OSM
        class NetworkLoader(osmium.SimpleHandler):
            def __init__(self):
                super().__init__()
                self.nodes = {}
                self.ways = []
            
            def node(self, n):
                self.nodes[n.id] = (n.lat, n.lon)
            
            def way(self, w):
                if 'highway' in dict(w.tags):
                    self.ways.append({
                        'id': w.id,
                        'nodes': [n.ref for n in w.nodes],
                        'tags': dict(w.tags)
                    })
        
        loader = NetworkLoader()
        loader.apply_file(osm_file, locations=True)
        
        print(f"OSM file loaded: {len(loader.nodes)} nodes, {len(loader.ways)} ways")
        
        # First pass: identify all nodes that are part of ways
        nodes_in_ways = set()
        for way in loader.ways:
            for node_ref in way['nodes']:
                if node_ref in loader.nodes:
                    nodes_in_ways.add(node_ref)
        
        print(f"Nodes in ways: {len(nodes_in_ways)}")
        
        # Build graph
        graph = RoadNetwork()
        nodes_map = {}  # Maps OSM node ID to our graph node ID
        node_id = 0
        
        # Only add nodes that are part of ways
        for osm_id in nodes_in_ways:
            if osm_id in loader.nodes:
                lat, lon = loader.nodes[osm_id]
                nodes_map[osm_id] = node_id
                graph.add_node(node_id, lat, lon)
                nodes_coords[node_id] = (lat, lon)
                node_id += 1
        
        # Add edges
        for way in loader.ways:
            tags = way['tags']
            highway = tags.get('highway', 'residential')
            
            maxspeed = tags.get('maxspeed', '50')
            try:
                speed_kmh = float(str(maxspeed).split()[0])
            except:
                speed_kmh = 50
            
            speed_kmh = max(speed_kmh, 10)
            
            lanes = tags.get('lanes', 1)
            try:
                lanes = int(lanes)
            except:
                lanes = 1
            
            node_ids = way['nodes']
            edges_added_for_way = 0
            for i in range(len(node_ids) - 1):
                osm_u = node_ids[i]
                osm_v = node_ids[i + 1]
                
                if osm_u not in nodes_map or osm_v not in nodes_map:
                    continue
                
                source = nodes_map[osm_u]
                target = nodes_map[osm_v]
                
                lat1, lon1 = loader.nodes[osm_u]
                lat2, lon2 = loader.nodes[osm_v]
                
                length_m = haversine_distance(lat1, lon1, lat2, lon2)
                
                # Add forward edge
                graph.add_edge(
                    source, target,
                    length_m=length_m,
                    speed_kmh=speed_kmh,
                    road_type=highway,
                    lanes=lanes,
                    max_speed=speed_kmh
                )
                edges_added_for_way += 1
                
                # Add reverse edge (bidirectional) unless it's a one-way street
                if 'oneway' not in tags or tags['oneway'] not in ['yes', 'true', '1', '-1']:
                    graph.add_edge(
                        target, source,
                        length_m=length_m,
                        speed_kmh=speed_kmh,
                        road_type=highway,
                        lanes=lanes,
                        max_speed=speed_kmh
                    )
                    edges_added_for_way += 1
        
        print(f"[OK] Graph loaded: {graph.get_node_count()} nodes, {graph.get_edge_count()} edges")
        
        # Verify graph has edges
        all_edges = graph.get_all_edges()
        if len(all_edges) == 0:
            print("[WARNING] Graph has no edges! Check OSM file.")
        else:
            print(f"[OK] Graph has {len(all_edges)} edges")
            # Check sample node connectivity
            sample_nodes = list(nodes_coords.keys())[:5]
            for node_id in sample_nodes:
                neighbors = graph.get_neighbors(node_id)
                print(f"  Node {node_id}: {len(neighbors)} outgoing edges")
        
        # Load ML model
        model_path = os.path.join('models', 'karachi_ml_model.pkl')
        if os.path.exists(model_path):
            ml_model = joblib.load(model_path)
            print(f"[OK] ML model loaded from {model_path}")
        else:
            print(f"[WARNING] ML model not found: {model_path}")
        
        return True
        
    except Exception as e:
        print(f"Error loading graph: {e}")
        import traceback
        traceback.print_exc()
        return False


def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate distance in meters."""
    R = 6371000
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)
    
    a = math.sin(delta_lat / 2) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    
    return R * c


def find_closest_node(lat, lon, search_radius_m=10000):
    """Find the closest node in the graph to given coordinates within a search radius."""
    if not nodes_coords:
        return None, float('inf')
    
    min_dist = float('inf')
    closest_node_id = None
    
    for node_id, (node_lat, node_lon) in nodes_coords.items():
        dist = haversine_distance(lat, lon, node_lat, node_lon)
        if dist < min_dist and dist <= search_radius_m:
            min_dist = dist
            closest_node_id = node_id
    
    return closest_node_id, min_dist


@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html', center=KARACHI_CENTER)


@app.route('/api/route', methods=['POST'])
def get_route():
    """Calculate route between two points."""
    try:
        # Parse request data
        data = request.get_json(force=True)
        
        if data is None:
            return jsonify({'error': 'Invalid JSON in request body'}), 400
        
        # Validate required fields
        required_fields = ['start_lat', 'start_lon', 'end_lat', 'end_lon']
        missing_fields = [f for f in required_fields if f not in data]
        if missing_fields:
            return jsonify({'error': f'Missing fields: {", ".join(missing_fields)}'}), 400
        
        start_lat = float(data['start_lat'])
        start_lon = float(data['start_lon'])
        end_lat = float(data['end_lat'])
        end_lon = float(data['end_lon'])
        use_ml = data.get('use_ml', False)
        
        # Validate coordinates are numbers
        if not all(isinstance(v, (int, float)) for v in [start_lat, start_lon, end_lat, end_lon]):
            return jsonify({'error': 'Coordinates must be numbers'}), 400
        
        if not graph:
            return jsonify({'error': 'Graph not loaded'}), 500
        
        # Find closest nodes
        start_node, start_dist = find_closest_node(start_lat, start_lon)
        end_node, end_dist = find_closest_node(end_lat, end_lon)
        
        if start_node is None or end_node is None:
            return jsonify({'error': 'Could not find closest nodes'}), 400
        
        if start_dist > 5000:  # 5km threshold
            return jsonify({'error': f'Start point too far from network ({start_dist:.0f}m). Try coordinates closer to Karachi streets.'}), 400
        
        if end_dist > 5000:
            return jsonify({'error': f'End point too far from network ({end_dist:.0f}m). Try coordinates closer to Karachi streets.'}), 400
        
        print(f"Route request: Start node {start_node} ({start_dist:.0f}m away), End node {end_node} ({end_dist:.0f}m away)")
        
        # Get baseline route
        path, baseline_time, baseline_distance = graph.dijkstra(start_node, end_node)
        
        if path is None:
            print(f"No path found between nodes {start_node} and {end_node}")
            # Check neighbors to debug connectivity
            start_neighbors = graph.get_neighbors(start_node)
            end_neighbors = graph.get_neighbors(end_node)
            print(f"Start node {start_node} has {len(start_neighbors)} neighbors")
            print(f"End node {end_node} has {len(end_neighbors)} neighbors")
            
            # Try finding any connected nodes
            if len(start_neighbors) == 0:
                return jsonify({'error': f'Start point not connected to road network. Try a different location.'}), 400
            if len(end_neighbors) == 0:
                return jsonify({'error': f'End point not connected to road network. Try a different location.'}), 400
                
            return jsonify({'error': f'No path found between these points. The locations might be in different network areas.'}), 400
        
        # Convert path to coordinates
        path_coords = []
        for node_id in path:
            if node_id in nodes_coords:
                lat, lon = nodes_coords[node_id]
                path_coords.append([lat, lon])
        
        result = {
            'success': True,
            'baseline': {
                'path': path_coords,
                'time_s': float(baseline_time),
                'time_m': float(baseline_time / 60),
                'distance_m': float(baseline_distance),
                'distance_km': float(baseline_distance / 1000),
                'nodes': len(path)
            }
        }
        
        # If ML model available and requested, compute optimized route
        if use_ml and ml_model:
            try:
                # Apply ML predictions
                edges = graph.get_all_edges()
                edge_features_list = []
                
                for edge in edges:
                    edge_features_list.append({
                        'length_m': edge.length_m,
                        'speed_kmh': edge.speed_kmh,
                        'lanes': edge.lanes,
                        'max_speed': edge.max_speed,
                        'road_type': edge.road_type
                    })
                
                predictions = ml_model.predict_batch(edge_features_list)
                
                # Update graph with ML predictions
                for i, edge in enumerate(edges):
                    if i < len(predictions):
                        graph.update_edge_weight(edge.source, edge.target, float(predictions[i]))
                
                # Get optimized route
                opt_path, opt_time, opt_distance = graph.dijkstra(start_node, end_node)
                
                if opt_path is not None:
                    # Convert to coordinates
                    opt_path_coords = []
                    for node_id in opt_path:
                        if node_id in nodes_coords:
                            lat, lon = nodes_coords[node_id]
                            opt_path_coords.append([lat, lon])
                    
                    # Calculate improvement
                    improvement = ((baseline_time - opt_time) / baseline_time * 100) if baseline_time > 0 else 0
                    
                    result['optimized'] = {
                        'path': opt_path_coords,
                        'time_s': float(opt_time),
                        'time_m': float(opt_time / 60),
                        'distance_m': float(opt_distance),
                        'distance_km': float(opt_distance / 1000),
                        'nodes': len(opt_path),
                        'improvement_pct': float(improvement)
                    }
                
                # Restore original weights for next request
                for edge in edges:
                    edge.calculate_travel_time()
                    graph.update_edge_weight(edge.source, edge.target, edge.travel_time_s)
                    
            except Exception as ml_error:
                print(f"ML processing error: {ml_error}")
                import traceback
                traceback.print_exc()
                # Continue without ML if error occurs
        
        return jsonify(result), 200
        
    except ValueError as e:
        print(f"Validation error: {e}")
        return jsonify({'error': f'Invalid input: {str(e)}'}), 400
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/api/stats')
def get_stats():
    """Get network statistics."""
    if not graph:
        return jsonify({'error': 'Graph not loaded'}), 500
    
    edges = graph.get_all_edges()
    times = [e.travel_time_s for e in edges]
    
    import statistics
    
    return jsonify({
        'nodes': graph.get_node_count(),
        'edges': graph.get_edge_count(),
        'avg_travel_time': statistics.mean(times),
        'center': KARACHI_CENTER,
        'bounds': KARACHI_BOUNDS,
        'model_loaded': ml_model is not None
    })


@app.route('/api/locations')
def get_locations():
    """Get list of locations - now relies on Overpass API instead of cached JSON."""
    # Return empty array - frontend will use Overpass API for real-time search
    return jsonify([])


@app.route('/api/search-overpass', methods=['GET'])
def search_overpass():
    """Search locations using Overpass API in real-time."""
    try:
        # Check if Overpass is available
        if not OVERPASS_AVAILABLE or OverpassLocations is None:
            return jsonify([]), 200
        
        query = request.args.get('q', '').strip()
        limit = request.args.get('limit', 15, type=int)
        
        if not query or len(query) < 2:
            return jsonify([]), 200
        
        overpass = OverpassLocations()
        
        # Use smart search which tries multiple strategies
        results = overpass.smart_search(query, limit=limit)
        
        return jsonify(results), 200
        
    except Exception as e:
        print(f"Overpass search error: {e}")
        # Return empty results instead of error - frontend will use cached search
        return jsonify([]), 200


if __name__ == '__main__':
    print("Initializing application...")
    if init_graph_and_model():
        print("[OK] Application ready!")
        print("Starting Flask server on http://localhost:5000")
        app.run(debug=True, port=5000, use_reloader=False)
    else:
        print("[ERROR] Failed to initialize application")
