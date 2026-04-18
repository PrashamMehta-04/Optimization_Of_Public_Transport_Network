import argparse

from algorithms import (
    baseline_edge_addition,
    baseline_node_addition,
    next_node_id,
    remove_critical_node,
    super_optimized_edge_addition,
    super_optimized_node_addition,
)
from base_network import (
    average_detour,
    build_graph,
    hub_reachability,
    mcsr,
    network_span_weighted,
    outskirt_accessibility,
    transfer_efficiency,
    weighted_avg_travel_time,
)


def run_experiment(dataset_path):
    G_initial = build_graph(dataset_path)
    G_common = G_initial.copy()
    removed_id, removed_data = remove_critical_node(G_common)

    results = {}
    node_ids = {}

    # --- PAPER 1 (Darvariu et al.): Edge Addition ---
    G_base_p1 = G_common.copy()
    G_base_p1 = baseline_edge_addition(G_base_p1)

    G_ours_p1 = G_common.copy()
    G_ours_p1 = super_optimized_edge_addition(G_ours_p1)

    # --- PAPER 2 (Zhao et al.): Node Addition ---
    # We apply node addition sequentially on top of the edge-added graphs
    G_base_p2 = G_base_p1.copy()
    new_id_base = next_node_id(G_base_p2)
    G_base_p2 = baseline_node_addition(G_base_p2)

    G_ours_p2 = G_ours_p1.copy()
    new_id_ours = next_node_id(G_ours_p2)
    G_ours_p2 = super_optimized_node_addition(G_ours_p2)

    def evaluate_6(G, hub_id=None):
        return {
            "1_Travel_Time": weighted_avg_travel_time(G),
            "2_Detour_Directness": 1.0 / average_detour(G),
            "3_Hub_Reach": hub_reachability(G, hub_id) if hub_id else 0.0,
            "4_Outskirt_Access": outskirt_accessibility(G),
            "5_Transfer_Eff": transfer_efficiency(G),
            "6_Network_Span": network_span_weighted(G),
        }

    results["Paper 1 (Edge)"] = evaluate_6(G_base_p1)
    results["Ours Phase 1 (Edge)"] = evaluate_6(G_ours_p1)
    results["Paper 2 (Node)"] = evaluate_6(G_base_p2, new_id_base)
    results["Ours Phase 2 (Node)"] = evaluate_6(G_ours_p2, new_id_ours)

    print(f"\nDataset: {dataset_path}")
    print(f"Removed critical node: {removed_data['name']} ({removed_id})")

    def print_comparison(name, baseline_key, ours_key):
        print("\n" + "=" * 85)
        print(f"--- {name} ---")
        print(f"{'Parameter':<25} | {'Baseline':<15} | {'Ours':<15} | {'Gain'}")
        print("-" * 85)
        for k in sorted(results[baseline_key].keys()):
            v_b = results[baseline_key][k]
            v_o = results[ours_key][k]
            if k == "3_Hub_Reach" and v_b == 0.0 and v_o == 0.0:
                continue
            if k in ["1_Travel_Time", "4_Outskirt_Access", "6_Network_Span"]:
                gain = (v_b / v_o) if v_o > 0 else float("inf")
            else:
                gain = (v_o / v_b) if v_b > 0 else float("inf")
            print(f"{k:<25} | {v_b:<15.4f} | {v_o:<15.4f} | {gain:.2f}x better")
        print("=" * 85)

    print_comparison(
        "Phase 1: Edge Addition (ref: Darvariu et al.)",
        "Paper 1 (Edge)",
        "Ours Phase 1 (Edge)",
    )
    print_comparison(
        "Phase 2: Node Addition (ref: Zhao et al.)",
        "Paper 2 (Node)",
        "Ours Phase 2 (Node)",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the transit restoration experiment."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default="Delhi-Metro-Network.csv",
        help="Path to the dataset CSV to evaluate.",
    )
    args = parser.parse_args()
    run_experiment(args.dataset)
