import osmnx as ox
import geopandas as gpd
import numpy as np
from sklearn.cluster import KMeans
import folium
import matplotlib.pyplot as plt
import networkx as nx
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
import time
from shapely.geometry import Point, LineString, MultiPolygon, mapping, Polygon
from shapely.ops import nearest_points, unary_union
import shapely

def get_school_coordinates(school_name, city="Reno", state="NV"):
    """Get coordinates for a school using Nominatim geocoding"""
    geolocator = Nominatim(user_agent="school_route_planner")
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1)
    
    search_queries = [
        f"{school_name} High School, {city}, {state}",
        f"{school_name} School, {city}, {state}",
        f"{school_name}, {city}, {state}"
    ]
    
    for query in search_queries:
        try:
            location = geocode(query)
            if location:
                return (location.latitude, location.longitude)
            time.sleep(1)
        except Exception as e:
            print(f"Error geocoding {query}: {e}")
            continue
    
    return None

def calculate_route_length(G, route):
    """Calculate the total length of a route in meters"""
    length = 0
    for u, v in zip(route[:-1], route[1:]):
        data = G.get_edge_data(u, v)
        if data is not None:
            min_length = min(d.get('length', 0) for d in data.values())
            length += min_length
    return length

def get_walking_distance_areas(G_walk, school_node, zone_geometry, max_walk_time=30):
    """
    Identify areas that are more than max_walk_time minutes from school
    max_walk_time: maximum walking time in minutes
    Returns: area that needs bus stops
    """
    # Average walking speed (meters per minute)
    walking_speed = 80  # ~5 km/h
    max_distance = walking_speed * max_walk_time
    
    # Get all nodes within walking distance
    reachable = nx.single_source_dijkstra_path_length(G_walk, school_node, weight='length')
    walkable_nodes = [node for node, dist in reachable.items() if dist <= max_distance]
    
    # Create a buffer around walkable nodes
    walkable_points = [Point(G_walk.nodes[node]['x'], G_walk.nodes[node]['y']) for node in walkable_nodes]
    walkable_area = unary_union([point.buffer(0.002) for point in walkable_points])  # Adjust buffer to ensure 30min distance
    
    # Get area that needs bus stops (zone minus walkable area)
    if isinstance(zone_geometry, MultiPolygon):
        needs_bus = MultiPolygon([geom for geom in zone_geometry.geoms if not geom.within(walkable_area)])
    else:
        needs_bus = zone_geometry.difference(walkable_area)
    
    return needs_bus

def place_bus_stops(needs_bus_area, num_points=20):
    """Place bus stops in areas that need them"""
    if needs_bus_area.is_empty:
        return np.array([])
    
    # Generate points along the geometry
    if isinstance(needs_bus_area, MultiPolygon):
        points = []
        for geom in needs_bus_area.geoms:
            boundary_coords = mapping(geom)['coordinates'][0]
            points.extend([[y, x] for x, y in boundary_coords])
    else:
        boundary_coords = mapping(needs_bus_area)['coordinates'][0]
        points = [[y, x] for x, y in boundary_coords]
    
    points = np.array(points)
    
    if len(points) == 0:
        return np.array([])

    # Use KMeans to distribute bus stops evenly in the area
    kmeans = KMeans(n_clusters=num_points, random_state=42)
    kmeans.fit(points)
    return kmeans.cluster_centers_


# 1. Load Zoning Data
print("Loading zoning data...")
zoning_data = gpd.read_file("ZoningData/High_School_Zones.geojson")

# 2. Get school coordinates
print("Getting school coordinates...")
school_locations = {}
for school in zoning_data['NAME'].unique():
    coords = get_school_coordinates(school)
    if coords:
        school_locations[school] = coords
        print(f"Found coordinates for {school}: {coords}")
    else:
        print(f"Could not find coordinates for {school}")

# 3. Load both walking and driving networks
print("Loading networks from OSM...")
city = "Reno, United States"
G_walk = ox.graph_from_place(city, network_type="walk")
G_drive = ox.graph_from_place(city, network_type="drive")

# 4. Initialize Folium Map
center_lat = np.mean([coords[0] for coords in school_locations.values()])
center_lon = np.mean([coords[1] for coords in school_locations.values()])
m = folium.Map(location=[center_lat, center_lon], zoom_start=12)

# Create a color generator for different schools
colors = ['blue', 'green', 'purple', 'orange', 'darkred', 'lightred', 'beige', 'darkblue', 'darkgreen', 'cadetblue']

# 5. Process each school
for school_idx, school in enumerate(school_locations):
    print(f"Processing routes for {school}...")
    school_color = colors[school_idx % len(colors)]
    
    school_layer = folium.FeatureGroup(name=school)
    
    # Get the zones for the current school
    school_zones = zoning_data[zoning_data['NAME'] == school]
    school_location = school_locations[school]
    
    # Add school marker
    school_layer.add_child(folium.Marker(
        location=school_location,
        popup=f"{school} (School)",
        icon=folium.Icon(color='red', icon='info-sign')
    ))
    
    # Get school node in both networks
    school_node_walk = ox.distance.nearest_nodes(G_walk, school_location[1], school_location[0])
    school_node_drive = ox.distance.nearest_nodes(G_drive, school_location[1], school_location[0])
    
    for idx, zone in school_zones.iterrows():
        zone_geometry = zone.geometry
        
        # Find areas that need bus stops (more than 30 min walk)
        needs_bus_area = get_walking_distance_areas(G_walk, school_node_walk, zone_geometry)
        
        if not needs_bus_area.is_empty:
            # Place bus stops in areas that need them
            stops = place_bus_stops(needs_bus_area)
            
            if len(stops) > 0:
                # Find nearest nodes for stops
                stop_nodes = [ox.distance.nearest_nodes(G_drive, lon, lat) for lat, lon in stops]
                
                # Create routes from each stop to the school
                for i, stop_node in enumerate(stop_nodes):
                    try:
                        route = nx.shortest_path(G_drive, stop_node, school_node_drive, weight='length')
                        route_length = calculate_route_length(G_drive, route)
                        distance_km = route_length / 1000
                        
                        # Add stop marker
                        school_layer.add_child(folium.Marker(
                            location=stops[i].tolist(),
                            popup=f"Bus Stop {i+1} for {school}<br>Distance to school: {distance_km:.2f} km",
                            icon=folium.Icon(color=school_color, icon='bus', prefix='fa')
                        ))
                        
                        # Add route to map
                        route_coords = [(G_drive.nodes[node]['y'], G_drive.nodes[node]['x']) for node in route]
                        school_layer.add_child(folium.PolyLine(
                            route_coords,
                            color=school_color,
                            weight=3,
                            opacity=0.8,
                            popup=f"Route to {school}: {distance_km:.2f} km"
                        ))
                    except nx.NetworkXNoPath:
                        print(f"Could not find route for stop {i+1} to {school}")

    # Add zone boundaries to the map
    folium.GeoJson(
        school_zones,
        style_function=lambda x: {
            'fillColor': school_color,
            'fillOpacity': 0.1,
            'color': school_color,
            'weight': 2
        }
    ).add_to(school_layer)
    
    m.add_child(school_layer)

# 6. Add layer control and save map
folium.LayerControl().add_to(m)
m.save("optimized_bus_routes.html")
print("Map saved as 'optimized_bus_routes.html'")