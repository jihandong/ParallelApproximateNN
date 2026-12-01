import argparse
import json
import re
import subprocess
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory


RECALL = re.compile(r"^Recall@10: (\S+)%$", re.MULTILINE)


def prepare_query_subset(dataset, subset, start, stop=None):
    metadata = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
    query_rows = metadata["query_rows"]
    count = (query_rows if stop is None else min(stop, query_rows)) - start
    if count < 1:
        raise SystemExit(f"No queries in the requested subset of {dataset}")
    metadata["query_rows"] = count
    link(dataset / "database.f32", subset / "database.f32")
    # The query and answer matrices have the same row order.
    for name, columns in (("queries.f32", "dimension"), ("neighbors.i32", "neighbors_per_query")):
        with (dataset / name).open("rb") as source:
            row_bytes = metadata[columns] * 4
            source.seek(start * row_bytes)
            (subset / name).write_bytes(source.read(count * row_bytes))
    (subset / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return count


def main():
    parser = argparse.ArgumentParser(description="Compare recall across nprobe values.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--nprobe-range", type=int, nargs=2, metavar=("LOW", "HIGH"), default=(8, 64))
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    low, high = args.nprobe_range
    if args.threads < 1 or args.stride < 1 or not 1 <= low <= high:
        parser.error("Use positive --threads and --stride, and 1 <= LOW <= HIGH.")
    nprobes = list(range(low, high + 1, args.stride))

    dataset = args.dataset.resolve()
    exe = args.executable.resolve()
    runs = {"faiss": [], "customized": []}
    with TemporaryDirectory(prefix="nprobe-", dir=dataset) as directory:
        tuning = Path(directory)
        count = prepare_query_subset(dataset, tuning, 0, 2_000)
        print(f"{dataset.name}: {count} tuning queries, {args.threads} threads", flush=True)
        for nprobe in nprobes:
            for impl, results in runs.items():
                label = f"{impl}, nprobe={nprobe}"
                print(label, flush=True)
                run = subprocess.run(
                    [str(exe), str(tuning), "--impl", impl, "--threads", str(args.threads),
                     "--nprobe", str(nprobe)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )
                config = re.search(r"^Config: .+$", run.stdout, re.MULTILINE)
                if config:
                    print(config[0], flush=True)
                if run.returncode == 1 and "Out-of-range neighbor ID at query " in run.stdout:
                    error = run.stdout.strip().splitlines()[-1]
                    results.append({"nprobe": nprobe, "error": error})
                    print(f"checker rejected: {error}", flush=True)
                    continue
                match = RECALL.search(run.stdout)
                if run.returncode or match is None:
                    raise SystemExit(f"Benchmark failed for {label}\n{run.stdout}")
                recall = float(match[1])
                results.append({"nprobe": nprobe, "recall_at_10": recall})
                print(f"Recall@10 {recall:.2f}%", flush=True)

    path = Path(f"{dataset.name}-nprobe.json")
    data = {"dataset": dataset.name, "threads": args.threads,
            "query_count": count, "nprobes": nprobes, "runs": runs}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
