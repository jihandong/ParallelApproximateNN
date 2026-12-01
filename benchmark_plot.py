import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure


def plot_threads(data, directory):
    dataset, runs = data["dataset"], data["runs"]
    comparison = Figure(figsize=(12, 4), constrained_layout=True)
    for ax, stage in zip(comparison.subplots(1, 3), ("Train", "Add", "Search")):
        for impl, results in runs.items():
            ax.plot([run["threads"] for run in results],
                    [run["seconds"][stage] for run in results], marker="o", label=impl)
        ax.set(title=stage, xlabel="Threads", ylabel="Seconds")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(alpha=0.25)
        ax.legend()
    comparison.suptitle(dataset)
    comparison.savefig(directory / f"{dataset}-threads.png", dpi=150)

    customized = runs["customized"]
    pies = [customized[0], customized[-1]] if len(customized) > 1 else customized
    breakdown = Figure(figsize=(11, 4) if len(pies) > 1 else (8, 4),
                       constrained_layout=True)
    axes = breakdown.subplots(1, len(pies), squeeze=False)[0]
    shares = []
    for ax, run in zip(axes, pies):
        parts = {}
        for component, ms in run["profile_ms"].items():
            stage, detail = component[4:].split(" ", 1) if component.startswith("IVF ") else ("Train", component)
            parts[f"{stage} / {detail}"] = ms
        parts["Others"] = max(0.0, sum(run["seconds"].values()) * 1000 - sum(parts.values()))
        total = sum(parts.values())
        shares.append({part: ms / total for part, ms in parts.items()})
        wedges, _ = ax.pie([parts[part] for part in shares[0]], startangle=90)
        ax.set_title(f"Threads = {run['threads']}")
    labels = [f"{part}: " + " / ".join(f"{share[part]:.2%}" for share in shares)
              for part in shares[0]]
    thread_counts = " / ".join(str(run["threads"]) for run in pies)
    axes[-1].legend(wedges, labels, title=f"Share by thread count ({thread_counts})",
                    loc="center left", bbox_to_anchor=(1, 0.5))
    breakdown.suptitle(f"{dataset}: customized profiled time")
    breakdown.savefig(directory / f"{dataset}-customized-pie.png", dpi=150, bbox_inches="tight")


def plot_nprobe(data, directory):
    figure = Figure(figsize=(9, 4), constrained_layout=True)
    for ax, field, label in zip(figure.subplots(1, 2, sharex=True),
                                ("recall_at_10", "search_seconds"),
                                ("Recall@10 (%)", "Search time (s)")):
        for impl, results in data["runs"].items():
            # An invalid setting leaves a gap in the curve.
            ax.plot([run["nprobe"] for run in results],
                    [run.get(field, float("nan")) for run in results], marker="o", label=impl)
        ax.set(xlabel="nprobe", ylabel=label, xticks=data["nprobes"])
        ax.grid(alpha=0.25)
        ax.legend()
    figure.suptitle(f"{data['dataset']} ({data['query_count']} tuning queries, {data['threads']} threads)")
    figure.savefig(directory / f"{data['dataset']}-nprobe.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description="Plot saved ANN benchmark results.")
    parser.add_argument("--threads-json", type=Path, required=True)
    parser.add_argument("--nprobe-json", type=Path, required=True)
    args = parser.parse_args()
    threads = json.loads(args.threads_json.read_text(encoding="utf-8"))
    nprobe = json.loads(args.nprobe_json.read_text(encoding="utf-8"))
    plot_threads(threads, args.threads_json.parent)
    plot_nprobe(nprobe, args.nprobe_json.parent)


if __name__ == "__main__":
    main()
