"""
Graph representation and construction for routing network.
Handles weighted directed graphs with real-world road network data.
"""

from typing import Dict, List, Tuple, Optional, Set
import heapq
from dataclasses import dataclass


@dataclass
class Edge:
    """Represents a directed edge in the road network."""
    source: int
    target: int
    length_m: float  # meters
    speed_kmh: float  # km/h
    travel_time_s: float  # seconds (calculated)
    road_type: str = "unknown"
    lanes: int = 1
    max_speed: float = 50.0
    
    def calculate_travel_time(self):
        """Calculate travel time from length and speed."""
        if self.speed_kmh <= 0:
            self.travel_time_s = float('inf')
        else:
            # time = distance / speed
            # Convert: meters to km, then divide by km/h to get hours, multiply by 3600 for seconds
            self.travel_time_s = (self.length_m / 1000.0) / self.speed_kmh * 3600


@dataclass
class Node:
    """Represents a node (intersection) in the road network."""
    node_id: int
    latitude: float
    longitude: float
    
    def __hash__(self):
        return hash(self.node_id)
    
    def __eq__(self, other):
        return self.node_id == other.node_id


class RoadNetwork:
    """
    Represents a weighted directed graph for road networks.
    Supports Dijkstra's algorithm for shortest path computation.
    """
    
    def __init__(self):
        self.nodes: Dict[int, Node] = {}
        self.edges: Dict[int, List[Edge]] = {}  # adjacency list: node_id -> list of outgoing edges
        self.edge_lookup: Dict[Tuple[int, int], Edge] = {}  # (source, target) -> Edge
    
    def add_node(self, node_id: int, latitude: float, longitude: float) -> None:
        """Add a node to the graph."""
        if node_id not in self.nodes:
            self.nodes[node_id] = Node(node_id, latitude, longitude)
            self.edges[node_id] = []
    
    def add_edge(self, source: int, target: int, length_m: float, speed_kmh: float,
                 road_type: str = "unknown", lanes: int = 1, max_speed: float = 50.0) -> None:
        """Add a directed edge to the graph."""
        # Ensure nodes exist
        if source not in self.nodes:
            self.add_node(source, 0.0, 0.0)
        if target not in self.nodes:
            self.add_node(target, 0.0, 0.0)
        
        # Create edge
        edge = Edge(source, target, length_m, speed_kmh, 0.0, road_type, lanes, max_speed)
        edge.calculate_travel_time()
        
        # Add to adjacency list
        self.edges[source].append(edge)
        
        # Add to lookup
        self.edge_lookup[(source, target)] = edge
    
    def update_edge_weight(self, source: int, target: int, new_travel_time_s: float) -> None:
        """Update the travel time weight of an edge (used for ML-optimized weights)."""
        key = (source, target)
        if key in self.edge_lookup:
            self.edge_lookup[key].travel_time_s = new_travel_time_s
    
    def get_edge_weight(self, source: int, target: int) -> float:
        """Get the travel time weight of an edge."""
        key = (source, target)
        if key in self.edge_lookup:
            return self.edge_lookup[key].travel_time_s
        return float('inf')
    
    def get_neighbors(self, node_id: int) -> List[Tuple[int, float]]:
        """Get all neighbors and edge weights from a node."""
        if node_id not in self.edges:
            return []
        return [(edge.target, edge.travel_time_s) for edge in self.edges[node_id]]
    
    def dijkstra(self, source: int, destination: int) -> Tuple[Optional[List[int]], float, float]:
        """
        Compute shortest path using Dijkstra's algorithm.
        
        Args:
            source: Start node ID
            destination: End node ID
        
        Returns:
            Tuple of (path as list of node IDs, total travel time in seconds, total distance in meters)
        """
        if source not in self.nodes or destination not in self.nodes:
            return None, float('inf'), 0.0
        
        # Distance and parent tracking
        distances = {node_id: float('inf') for node_id in self.nodes}
        distances[source] = 0.0
        parents = {node_id: None for node_id in self.nodes}
        
        # Priority queue: (distance, node_id)
        pq = [(0.0, source)]
        visited = set()
        
        while pq:
            current_dist, current_node = heapq.heappop(pq)
            
            if current_node in visited:
                continue
            visited.add(current_node)
            
            # If we reached destination, we can stop
            if current_node == destination:
                break
            
            # Relax edges
            for neighbor, edge_weight in self.get_neighbors(current_node):
                if neighbor not in visited:
                    new_dist = current_dist + edge_weight
                    if new_dist < distances[neighbor]:
                        distances[neighbor] = new_dist
                        parents[neighbor] = current_node
                        heapq.heappush(pq, (new_dist, neighbor))
        
        # Reconstruct path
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
            key = (u, v)
            if key in self.edge_lookup:
                total_distance += self.edge_lookup[key].length_m
        
        return path, distances[destination], total_distance
    
    def get_path_edges(self, path: List[int]) -> List[Tuple[int, int, float]]:
        """Get edge information for a path."""
        edges_info = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            key = (u, v)
            if key in self.edge_lookup:
                edge = self.edge_lookup[key]
                edges_info.append((u, v, edge.travel_time_s))
        return edges_info
    
    def get_all_edges(self) -> List[Edge]:
        """Get all edges in the graph."""
        all_edges = []
        for edge_list in self.edges.values():
            all_edges.extend(edge_list)
        return all_edges
    
    def get_node_count(self) -> int:
        """Get total number of nodes."""
        return len(self.nodes)
    
    def get_edge_count(self) -> int:
        """Get total number of edges."""
        return len(self.edge_lookup)
    
    def get_node_coords(self, node_id: int) -> Optional[Tuple[float, float]]:
        """Get latitude and longitude of a node."""
        if node_id in self.nodes:
            node = self.nodes[node_id]
            return (node.latitude, node.longitude)
        return None
