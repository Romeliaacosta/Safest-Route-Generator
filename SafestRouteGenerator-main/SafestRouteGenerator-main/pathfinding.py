import osmnx as ox
import networkx as nx
from geopy.distance import geodesic
import matplotlib.pyplot as plt
from shapely.geometry import LineString
import numpy as np
import math
import random
from queue import PriorityQueue
import heapq



def get_graph(city: str = "Austin, Texas"):
    """Download the street network of the city."""
    return ox.graph_from_place(city, network_type='drive')

def get_nearest_nodes(G, start_coords, end_coords):
    """Get the nearest nodes to the given coordinates."""
    start_node = ox.distance.nearest_nodes(G, X=start_coords[1], Y=start_coords[0])
    end_node = ox.distance.nearest_nodes(G, X=end_coords[1], Y=end_coords[0])
    return start_node, end_node

def get_subgraph(start_coords, end_coords, buffer_m=1000):
    """
    Download a drivable street subgraph covering both coordinates with buffer.
    """
    # Compute midpoint between the two coordinates
    center_lat = (start_coords[0] + end_coords[0]) / 2
    center_lon = (start_coords[1] + end_coords[1]) / 2
    center_point = (center_lat, center_lon)

    # Estimate distance between start and end
    base_distance = geodesic(start_coords, end_coords).meters

    # Define total distance to cover both and some extra room
    dist = base_distance / 2 + buffer_m

    # Download the graph centered at the midpoint
    G = ox.graph_from_point(center_point, dist=dist, network_type='drive')

    # Get the nearest nodes
    start_node = ox.distance.nearest_nodes(G, X=start_coords[1], Y=start_coords[0])
    end_node = ox.distance.nearest_nodes(G, X=end_coords[1], Y=end_coords[0])

    return G, start_node, end_node

def extract_edge_midpoints(G):
    """
    Extract midpoints (lat, lon) of all edges in the graph that have geometry.
    Returns a list of (lat, lon) tuples.
    """
    midpoints = []

    for u, v, data in G.edges(data=True):
        if 'geometry' in data:
            line: LineString = data['geometry']
            midpoint = line.interpolate(0.5, normalized=True)
            lat, lon = midpoint.y, midpoint.x  # note: shapely uses (x=lon, y=lat)
        else:
            # Straight edge — use midpoint between nodes
            x1, y1 = G.nodes[u]['x'], G.nodes[u]['y']
            x2, y2 = G.nodes[v]['x'], G.nodes[v]['y']
            lon, lat = (x1 + x2) / 2, (y1 + y2) / 2

        midpoints.append((lat, lon))

    return midpoints

def add_heuristic_weights(G, weights_by_midpoint):
    """
    Modify the graph by adding custom weights to edges based on midpoint lookup.
    weights_by_midpoint: dict mapping (lat, lon) -> weight
    """
    for u, v, data in G.edges(data=True):
        # Get edge midpoint
        if 'geometry' in data:
            line = data['geometry']
            midpoint = line.interpolate(0.5, normalized=True)
            lat, lon = round(midpoint.y, 6), round(midpoint.x, 6)
        else:
            # Fallback to straight midpoint between nodes
            x1, y1 = G.nodes[u]['x'], G.nodes[u]['y']
            x2, y2 = G.nodes[v]['x'], G.nodes[v]['y']
            lon = round((x1 + x2) / 2, 6)
            lat = round((y1 + y2) / 2, 6)

        # Assign weight
        if (lat, lon) in weights_by_midpoint:
            data['weight'] = weights_by_midpoint[(lat, lon)]
        else:
            # Default weight logic
            data['weight'] = data.get('length', 1)
            if 'highway' in data:
                highway_type = data['highway'][0] if isinstance(data['highway'], list) else data['highway']
                if highway_type in ['motorway', 'trunk']:
                    data['weight'] *= 1.5

    return G

class GraphNode:
    """A node class for A* Pathfinding in a NetworkX graph"""
    def __init__(self, node_id, parent=None):
        self.node_id = node_id  # OSM node ID
        self.parent = parent
        self.g = 0  # Cost from start node
        self.h = 0  # Heuristic cost to goal
        self.f = 0  # Total cost

    def __lt__(self, other):
        return self.f < other.f

def heuristic_distance(G, node1, node2, heuristic=2):
    """Compute heuristic based on node coordinates."""
    x1, y1 = G.nodes[node1]['x'], G.nodes[node1]['y']
    x2, y2 = G.nodes[node2]['x'], G.nodes[node2]['y']

    if heuristic == 1:  # No heuristic
        return 0
    elif heuristic == 2:  # Manhattan
        return abs(x1 - x2) + abs(y1 - y2)
    elif heuristic == 3:  # Euclidean
        return math.hypot(x1 - x2, y1 - y2)
    elif heuristic == 4:  # Euclidean with noise
        error = math.dist([x1, y1], [x2, y2]) + random.choice([-3, -2, -1, 1, 2, 3])
        return max(error, 0)
    else:
        return 0

def astar_graph(G, start_node, end_node, heuristic=2):
    """
    A* algorithm for OSMnx/NetworkX graph.
    Returns path (list of node IDs), number of explored nodes, and total cost.
    """
    open_set = PriorityQueue()
    start = GraphNode(start_node)
    start.h = heuristic_distance(G, start_node, end_node, heuristic)
    start.f = start.g + start.h
    open_set.put((start.f, start))
    visited = set()
    node_map = {start_node: start}

    while not open_set.empty():
        current_f, current = open_set.get()
        visited.add(current.node_id)

        if current.node_id == end_node:
            # Reconstruct path
            path = []
            total_cost = current.g
            while current:
                path.append(current.node_id)
                current = current.parent
            return path[::-1], len(visited), total_cost

        for neighbor in G.neighbors(current.node_id):
            if neighbor in visited:
                continue

            edge_data = min(G.get_edge_data(current.node_id, neighbor).values(), key=lambda d: d['weight'])
            tentative_g = current.g + edge_data['length']

            if neighbor not in node_map or tentative_g < node_map[neighbor].g:
                neighbor_node = GraphNode(neighbor, current)
                neighbor_node.g = tentative_g
                neighbor_node.h = heuristic_distance(G, neighbor, end_node, heuristic)
                neighbor_node.f = neighbor_node.g + neighbor_node.h
                node_map[neighbor] = neighbor_node
                open_set.put((neighbor_node.f, neighbor_node))

    return None, len(visited), -1  # No path found

def dijkstra(graph, start_node, goal_node):
    """
    Dijkstra's algorithm to find the shortest path from start_node to goal_node.
    Returns: (path, total_cost, visited_nodes_count)
    """
    frontier = [(0, start_node)]  # (cost, node)
    came_from = {}
    cost_so_far = {start_node: 0}
    visited_count = 0  # Track number of visited nodes

    while frontier:
        current_cost, current_node = heapq.heappop(frontier)
        visited_count += 1  # Node is considered visited here

        if current_node == goal_node:
            # Reconstruct path
            path = [current_node]
            while current_node in came_from:
                current_node = came_from[current_node]
                path.append(current_node)
            path.reverse()
            return path, cost_so_far[goal_node], visited_count

        for neighbor in graph.neighbors(current_node):
            # Get the shortest edge weight (if multiple parallel edges)
            edge_data = min(graph.get_edge_data(current_node, neighbor).values(), key=lambda d: d.get('weight', 1))
            weight = edge_data.get('weight', 1)
            new_cost = current_cost + weight

            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current_node
                heapq.heappush(frontier, (new_cost, neighbor))

    return [], float('inf'), visited_count

def plot_path(G, path):
    """Visualize the graph and the computed path."""
    map = ox.plot_graph_route(G, path, node_size=0, edge_linewidth=2)

def plot_graph(G):
    """Visualize the street network graph."""
    maps = ox.plot_graph(G)

# Example
#G = get_graph()
#print(G)
start_coords = (30.2672, -97.7431)
end_coords = (30.28398, -97.73036)

G, start_node, end_node = get_subgraph(start_coords, end_coords)
print(G)
print(start_node)
print(end_node)
plot_graph(G)
#for u, v, data in G.edges(data=True):
    #print(data['length'])

edges_coords = extract_edge_midpoints(G)
print(edges_coords[:5])
G = add_heuristic_weights(G, [])
path, num_nodes, cost = astar_graph(G, start_node, end_node)
print(cost)
print(num_nodes)
path2, cost, num = dijkstra(G, start_node, end_node)
plot_path(G, path)
plot_path(G, path2)
print(cost)
print(num)