import random
import re

import networkx as nx
import numpy as np
import pandas as pd

LARGE_GRAPH_THRESHOLD = 1000
SAMPLE_SEED = 42


def _sample_nodes(nodes, k, seed=SAMPLE_SEED):
    nodes = list(nodes)
    if len(nodes) <= k:
        return nodes
    return random.Random(seed).sample(nodes, k)


def build_graph(csv_path):
    df = pd.read_csv(csv_path)
    if {"Station ID", "Station Name", "Line", "Latitude", "Longitude"}.issubset(
        df.columns
    ):
        G = nx.Graph()

        def clean_name(name):
            return re.sub(r"\s*\[Conn:.*\]", "", name).strip()

        df["Clean Name"] = df["Station Name"].apply(clean_name)
        canonical_id = {}
        for _, row in df.iterrows():
            name = row["Clean Name"]
            if name not in canonical_id:
                canonical_id[name] = row["Station ID"]
        for _, row in df.iterrows():
            c_id = canonical_id[row["Clean Name"]]
            if not G.has_node(c_id):
                G.add_node(
                    c_id,
                    name=row["Clean Name"],
                    lat=row["Latitude"],
                    lon=row["Longitude"],
                )
        for line in df["Line"].unique():
            line_stations = df[df["Line"] == line].sort_values(
                "Distance from Start (km)"
            )
            records = line_stations.to_dict("records")
            for i in range(len(records) - 1):
                u_id = canonical_id[records[i]["Clean Name"]]
                v_id = canonical_id[records[i + 1]["Clean Name"]]
                if u_id != v_id:
                    u_node, v_node = G.nodes[u_id], G.nodes[v_id]
                    dist = (
                        np.sqrt(
                            (u_node["lat"] - v_node["lat"]) ** 2
                            + (u_node["lon"] - v_node["lon"]) ** 2
                        )
                        + 1e-6
                    )
                    G.add_edge(u_id, v_id, weight=dist)
        return G

    if {"source", "target", "distance"}.issubset(df.columns):
        G = nx.Graph()
        for _, row in df.iterrows():
            u = row["source"]
            v = row["target"]
            weight = float(row["distance"])
            if not G.has_node(u):
                G.add_node(u, name=str(u))
            if not G.has_node(v):
                G.add_node(v, name=str(v))
            G.add_edge(u, v, weight=weight)

        # Edge-list datasets do not provide coordinates. A deterministic
        # pseudo-geometric layout supplies surrogate 2D positions so the same
        # heuristics and geometry-based metrics can still run without SciPy.
        pos = nx.random_layout(G, seed=42)
        for node, (lat, lon) in pos.items():
            G.nodes[node]["lat"] = float(lat)
            G.nodes[node]["lon"] = float(lon)
        return G

    raise ValueError(f"Unsupported dataset format for {csv_path}")


# 1. TRAVEL TIME (WATT)
def weighted_avg_travel_time(G):
    n = len(G.nodes)
    if n <= 1:
        return 0
    if n > LARGE_GRAPH_THRESHOLD:
        total_time = 0
        count = 0
        for u in _sample_nodes(G.nodes, 120):
            lengths = nx.single_source_dijkstra_path_length(G, u, weight="weight")
            total_time += sum(d for v, d in lengths.items() if v != u)
            count += sum(1 for v in lengths if v != u)
        return total_time / count if count > 0 else 1000
    lengths = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    total_time = 0
    count = 0
    for u in G.nodes:
        for v in G.nodes:
            if u != v:
                d = lengths.get(u, {}).get(v, None)
                if d is not None:
                    total_time += d
                    count += 1
    return total_time / count if count > 0 else 1000


# 2. DETOUR INDEX (Directness)
def average_detour(G):
    if len(G.nodes) > LARGE_GRAPH_THRESHOLD:
        detours = []
        for u in _sample_nodes(G.nodes, 80):
            lengths = nx.single_source_dijkstra_path_length(G, u, weight="weight")
            for v in _sample_nodes([node for node in lengths if node != u], 80):
                path_d = lengths[v]
                u_n, v_n = G.nodes[u], G.nodes[v]
                euclidean = (
                    np.sqrt(
                        (u_n["lat"] - v_n["lat"]) ** 2 + (u_n["lon"] - v_n["lon"]) ** 2
                    )
                    + 1e-6
                )
                detours.append(path_d / euclidean)
        return np.mean(detours) if detours else 100
    lengths = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    detours = []
    for u in G.nodes:
        for v in G.nodes:
            if u < v:
                path_d = lengths.get(u, {}).get(v, None)
                if path_d:
                    u_n, v_n = G.nodes[u], G.nodes[v]
                    euclidean = (
                        np.sqrt(
                            (u_n["lat"] - v_n["lat"]) ** 2
                            + (u_n["lon"] - v_n["lon"]) ** 2
                        )
                        + 1e-6
                    )
                    detours.append(path_d / euclidean)
    return np.mean(detours) if detours else 100


# 3. HUB REACHABILITY (New Node Power)
def hub_reachability(G, hub_id):
    # What % of nodes are within 1km of the hub via the network?
    lengths = nx.single_source_dijkstra_path_length(G, hub_id, weight="weight")
    reachable = [d for d in lengths.values() if d <= 0.1]  # 0.1 deg ~ 10km
    return len(reachable) / len(G.nodes)


# 4. OUTSKIRT ACCESSIBILITY
def outskirt_accessibility(G):
    # Travel distance for the farthest 10% nodes to the rest of the network
    largest_cc_nodes = max(nx.connected_components(G), key=len)
    largest_cc = G.subgraph(largest_cc_nodes)
    if len(largest_cc) > LARGE_GRAPH_THRESHOLD:
        ecc_est = {node: 0 for node in largest_cc.nodes}
        for source in _sample_nodes(largest_cc.nodes, 32):
            lengths = nx.single_source_dijkstra_path_length(
                largest_cc, source, weight="weight"
            )
            for node, dist in lengths.items():
                if dist > ecc_est[node]:
                    ecc_est[node] = dist
        farthest_nodes = sorted(ecc_est, key=ecc_est.get, reverse=True)[
            : max(1, int(len(G) * 0.1))
        ]
        outskirt_dist = []
        for u in farthest_nodes:
            lengths = nx.single_source_dijkstra_path_length(G, u, weight="weight")
            outskirt_dist.extend(d for v, d in lengths.items() if v != u)
        return np.mean(outskirt_dist) if outskirt_dist else 1000
    ecc = nx.eccentricity(largest_cc, weight="weight")
    farthest_nodes = sorted(ecc, key=ecc.get, reverse=True)[: int(len(G) * 0.1)]
    lengths = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    outskirt_dist = []
    for u in farthest_nodes:
        for v in G.nodes:
            if u != v:
                d = lengths.get(u, {}).get(v, None)
                if d:
                    outskirt_dist.append(d)
    return np.mean(outskirt_dist) if outskirt_dist else 1000


# 5. TRANSFER EFFICIENCY (1 / APL_topological)
def transfer_efficiency(G):
    largest_cc = G.subgraph(max(nx.connected_components(G), key=len))
    if len(largest_cc) > LARGE_GRAPH_THRESHOLD:
        total = 0
        count = 0
        for source in _sample_nodes(largest_cc.nodes, 120):
            lengths = nx.single_source_shortest_path_length(largest_cc, source)
            total += sum(d for v, d in lengths.items() if v != source)
            count += sum(1 for v in lengths if v != source)
        apl = total / count if count > 0 else 0
        return 1.0 / apl if apl > 0 else 0
    apl = nx.average_shortest_path_length(largest_cc)
    return 1.0 / apl if apl > 0 else 0


# 6. NETWORK SPAN (Diameter)
def network_span_weighted(G):
    largest_cc = G.subgraph(max(nx.connected_components(G), key=len))
    if len(largest_cc) > LARGE_GRAPH_THRESHOLD:
        start = next(iter(largest_cc.nodes))
        best = 0
        for _ in range(5):
            lengths = nx.single_source_dijkstra_path_length(
                largest_cc, start, weight="weight"
            )
            farthest_node, farthest_dist = max(
                lengths.items(), key=lambda item: item[1]
            )
            best = max(best, farthest_dist)
            start = farthest_node
        return best
    ecc = nx.eccentricity(largest_cc, weight="weight")
    return max(ecc.values())


def mcsr(G):
    if len(G.nodes) == 0:
        return 0
    comps = list(nx.connected_components(G))
    return len(max(comps, key=len)) / len(G.nodes)
