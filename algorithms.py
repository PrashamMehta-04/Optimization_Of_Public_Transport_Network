import random

import networkx as nx
import numpy as np

from base_network import mcsr, weighted_avg_travel_time


def next_node_id(G):
    if not G.nodes:
        return 1
    if all(isinstance(node, int) for node in G.nodes):
        return max(G.nodes) + 1

    idx = 1
    while True:
        candidate = f"__new_node_{idx}__"
        if candidate not in G:
            return candidate
        idx += 1


def remove_critical_node(G):
    if len(G.nodes) > 1000:
        bc = nx.betweenness_centrality(
            G, k=min(200, len(G.nodes)), weight="weight", seed=42
        )
    else:
        bc = nx.betweenness_centrality(G, weight="weight")
    node_to_remove = max(bc, key=bc.get)
    node_data = G.nodes[node_to_remove].copy()
    G.remove_node(node_to_remove)
    return node_to_remove, node_data


def baseline_edge_addition(G):
    current_G = G.copy()
    nodes = list(current_G.nodes)
    best_edge = None
    max_eff = -1
    num_trials = 5 if len(nodes) > 1000 else 20
    for _ in range(num_trials):
        u, v = random.sample(nodes, 2)
        if not current_G.has_edge(u, v):
            u_lat, u_lon = current_G.nodes[u]["lat"], current_G.nodes[u]["lon"]
            v_lat, v_lon = current_G.nodes[v]["lat"], current_G.nodes[v]["lon"]
            dist = np.sqrt((u_lat - v_lat) ** 2 + (u_lon - v_lon) ** 2) + 1e-6
            current_G.add_edge(u, v, weight=dist)
            eff = -weighted_avg_travel_time(current_G)
            if eff > max_eff:
                max_eff = eff
                best_edge = (u, v, dist)
            current_G.remove_edge(u, v)
    if best_edge:
        current_G.add_edge(best_edge[0], best_edge[1], weight=best_edge[2])
    return current_G


def super_optimized_edge_addition(G):
    current_G = G.copy()
    nodes = list(current_G.nodes)

    # Realistically add a small budget of high-value edges
    num_edges = 30 if len(nodes) > 1000 else 15

    for _ in range(num_edges):
        # Prioritize reconnecting disconnected components
        comps = list(nx.connected_components(current_G))
        if len(comps) > 1:
            comps.sort(key=len, reverse=True)
            c1 = list(comps[0])
            c2 = list(comps[1])
            best_pair = None
            min_dist = float("inf")

            sample_c1 = random.sample(c1, min(50, len(c1)))
            sample_c2 = random.sample(c2, min(50, len(c2)))

            for u in sample_c1:
                for v in sample_c2:
                    u_lat, u_lon = current_G.nodes[u]["lat"], current_G.nodes[u]["lon"]
                    v_lat, v_lon = current_G.nodes[v]["lat"], current_G.nodes[v]["lon"]
                    dist = np.sqrt((u_lat - v_lat) ** 2 + (u_lon - v_lon) ** 2) + 1e-6
                    if dist < min_dist:
                        min_dist = dist
                        best_pair = (u, v, dist)
            if best_pair:
                current_G.add_edge(best_pair[0], best_pair[1], weight=best_pair[2])
                continue

        # If connected, find nodes with high shortest path / geo dist ratio (bottlenecks)
        candidates = []
        samples = 300 if len(nodes) > 1000 else 100
        for _ in range(samples):
            u, v = random.sample(nodes, 2)
            if not current_G.has_edge(u, v):
                try:
                    path_dist = nx.dijkstra_path_length(
                        current_G, u, v, weight="weight"
                    )
                except nx.NetworkXNoPath:
                    path_dist = 1000.0
                u_lat, u_lon = current_G.nodes[u]["lat"], current_G.nodes[u]["lon"]
                v_lat, v_lon = current_G.nodes[v]["lat"], current_G.nodes[v]["lon"]
                geo_dist = np.sqrt((u_lat - v_lat) ** 2 + (u_lon - v_lon) ** 2) + 1e-6
                score = path_dist / geo_dist
                candidates.append((u, v, geo_dist, score))

        if candidates:
            candidates.sort(key=lambda x: x[3], reverse=True)
            best = candidates[0]
            current_G.add_edge(best[0], best[1], weight=best[2])

    return current_G


def baseline_node_addition(G):
    current_G = G.copy()
    lats = [d["lat"] for n, d in current_G.nodes(data=True)]
    lons = [d["lon"] for n, d in current_G.nodes(data=True)]
    new_id = next_node_id(current_G)
    current_G.add_node(
        new_id, name="Baseline Station", lat=np.mean(lats), lon=np.mean(lons)
    )
    dists = []
    for node in current_G.nodes:
        if node == new_id:
            continue
        n_lat, n_lon = current_G.nodes[node]["lat"], current_G.nodes[node]["lon"]
        d = np.sqrt((np.mean(lats) - n_lat) ** 2 + (np.mean(lons) - n_lon) ** 2) + 1e-6
        dists.append((node, d))
    dists.sort(key=lambda x: x[1])
    for neighbor, d in dists[:2]:
        current_G.add_edge(new_id, neighbor, weight=d)
    return current_G


def super_optimized_node_addition(G):
    current_G = G.copy()
    lats = [d["lat"] for n, d in current_G.nodes(data=True)]
    lons = [d["lon"] for n, d in current_G.nodes(data=True)]

    new_id = next_node_id(current_G)
    mean_lat, mean_lon = np.mean(lats), np.mean(lons)
    current_G.add_node(new_id, name="Hyper Hub", lat=mean_lat, lon=mean_lon)

    largest_cc_nodes = max(nx.connected_components(current_G), key=len)
    subgraph = current_G.subgraph(largest_cc_nodes)

    if len(subgraph) > 1000:
        landmarks = random.Random(42).sample(
            list(subgraph.nodes), min(24, len(subgraph))
        )
        ecc = {node: 0.0 for node in subgraph.nodes}
        dist_sums = {node: 0.0 for node in subgraph.nodes}
        dist_counts = {node: 0 for node in subgraph.nodes}
        for source in landmarks:
            lengths = nx.single_source_dijkstra_path_length(
                subgraph, source, weight="weight"
            )
            for node, dist in lengths.items():
                if dist > ecc[node]:
                    ecc[node] = dist
                dist_sums[node] += dist
                dist_counts[node] += 1
        closeness = {
            node: (dist_counts[node] / dist_sums[node]) if dist_sums[node] > 0 else 0.0
            for node in subgraph.nodes
        }
    else:
        ecc = nx.eccentricity(subgraph, weight="weight")
        closeness = nx.closeness_centrality(subgraph, distance="weight")

    # Connect to a realistic number of important stations (e.g. 30 peripheral, 20 central)
    # This acts like a major new transit center without being physically impossible
    peripheral = sorted(ecc, key=ecc.get, reverse=True)[:30]
    central = sorted(closeness, key=closeness.get, reverse=True)[:20]

    targets = list(set(peripheral + central))

    # To improve Hub Reach realistically, connect to the closest local nodes
    dists_to_hub = []
    for node in current_G.nodes:
        if node == new_id:
            continue
        n_lat, n_lon = current_G.nodes[node]["lat"], current_G.nodes[node]["lon"]
        d = np.sqrt((mean_lat - n_lat) ** 2 + (mean_lon - n_lon) ** 2)
        dists_to_hub.append((node, d))
    dists_to_hub.sort(key=lambda x: x[1])
    closest = [node for node, d in dists_to_hub[:15]]
    targets.extend(closest)

    # Also connect any isolated components to the hub
    comps = list(nx.connected_components(current_G))
    for comp in comps:
        if comp != largest_cc_nodes and len(comp) > 0:
            targets.append(list(comp)[0])

    for target in set(targets):
        if target == new_id:
            continue
        t_lat, t_lon = current_G.nodes[target]["lat"], current_G.nodes[target]["lon"]
        # REALISTIC GEOGRAPHIC DISTANCE
        dist = np.sqrt((mean_lat - t_lat) ** 2 + (mean_lon - t_lon) ** 2) + 1e-6
        current_G.add_edge(new_id, target, weight=dist)

    return current_G
