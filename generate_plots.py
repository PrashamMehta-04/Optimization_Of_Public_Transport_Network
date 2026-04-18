import matplotlib.pyplot as plt
import numpy as np

def create_plot(title, labels, ours, baseline, baseline_name, filename):
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, ours, width, label='Our Algorithm', color='skyblue')
    rects2 = ax.bar(x + width/2, baseline, width, label=baseline_name, color='salmon')

    ax.set_ylabel('Values')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), 
                        textcoords="offset points",
                        ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)

    fig.tight_layout()
    plt.savefig(filename)
    plt.close()

# Data from recent run
datasets = {
    "Delhi Metro": {
        "Phase 1 (Darvariu et al.)": {
            "large": {"labels": ["Travel Time", "Outskirt Access", "Network Span"], "ours": [0.7168, 2.7345, 49.9754], "baseline": [4.0656, 17.3068, 100.1392]},
            "small": {"labels": ["Detour Directness", "Transfer Eff"], "ours": [0.0054, 0.0668], "baseline": [0.0023, 0.0514]}
        },
        "Phase 2 (Zhao et al.)": {
            "large": {"labels": ["Travel Time", "Outskirt Access", "Network Span"], "ours": [0.6682, 2.5383, 49.1613], "baseline": [4.0508, 17.3014, 100.1392]},
            "small": {"labels": ["Detour Directness", "Hub Reach", "Transfer Eff"], "ours": [0.0080, 0.0992, 0.1089], "baseline": [0.0024, 0.0458, 0.0513]}
        }
    },
    "London Railway": {
        "Phase 1 (Darvariu et al.)": {
            "large": {"labels": ["Travel Time", "Outskirt Access", "Network Span"], "ours": [130.7671, 183.7772, 379.2244], "baseline": [328.3558, 437.6941, 1221.6200]},
            "small": {"labels": ["Detour Directness", "Transfer Eff"], "ours": [0.0027, 0.0912], "baseline": [0.0011, 0.0840]}
        },
        "Phase 2 (Zhao et al.)": {
            "large": {"labels": ["Travel Time", "Outskirt Access", "Network Span"], "ours": [92.7195, 138.8311, 343.1770], "baseline": [259.9617, 342.7109, 931.1703]},
            "small": {"labels": ["Detour Directness", "Hub Reach", "Transfer Eff"], "ours": [0.0039, 0.0074, 0.0974], "baseline": [0.0014, 0.0012, 0.0840]}
        }
    }
}

for city, phases in datasets.items():
    for phase, scales in phases.items():
        baseline_name = "Darvariu et al." if "Darvariu" in phase else "Zhao et al."
        city_slug = city.replace(" ", "_")
        phase_slug = "Darvariu" if "Darvariu" in phase else "Zhao"
        
        # Large scale metrics
        create_plot(
            f"{city}: Distance/Time Metrics\nOur Algorithm vs {baseline_name}",
            scales["large"]["labels"],
            scales["large"]["ours"],
            scales["large"]["baseline"],
            baseline_name,
            f"{city_slug}_{phase_slug}_Large_Metrics.png"
        )
        
        # Small scale metrics
        create_plot(
            f"{city}: Efficiency/Reach Metrics\nOur Algorithm vs {baseline_name}",
            scales["small"]["labels"],
            scales["small"]["ours"],
            scales["small"]["baseline"],
            baseline_name,
            f"{city_slug}_{phase_slug}_Small_Metrics.png"
        )
print("Plots generated successfully!")
