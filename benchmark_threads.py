import argparse
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_nprobe import prepare_query_subset


STAGES = ("Train", "Add", "Search")
RESULTS = re.compile(
    r"^Train: (\S+) seconds\nAdd: (\S+) seconds\n"
    r"\d+ queries in (\S+) seconds\nRecall@10: (\S+)%$",
    re.MULTILINE,
)
PROFILE_TIMINGS = re.compile(
    r"^(K-means\+\+|Lloyd|IVF Add|IVF Search) profiling \(ms\): (.+)$", re.MULTILINE
)


def profiling_times(output):
    profiles = dict(PROFILE_TIMINGS.findall(output))
    if len(profiles) != 4:
        raise SystemExit("Rebuild the current ann with -DPROFILING_MODE=ON.")
    parts = {}
    for stage, fields in profiles.items():
        for field in fields.split(", "):
            name, milliseconds = field.split("=", 1)
            parts[f"{stage} {name}"] = float(milliseconds)
    return parts


def main():
    parser = argparse.ArgumentParser(description="Compare ANN stage times across thread counts.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--max-threads", type=int, required=True)
    parser.add_argument("--nprobe", type=int, required=True)
    args = parser.parse_args()
    if args.max_threads < 1 or args.nprobe < 1:
        parser.error("--max-threads and --nprobe must be positive")

    exe = args.executable.resolve()
    dataset = args.dataset.resolve()
    runs = {"faiss": [], "customized": []}
    with TemporaryDirectory(prefix="threads-", dir=dataset) as directory:
        test = Path(directory)
        count = prepare_query_subset(dataset, test, 2_000)
        for threads in range(1, args.max_threads + 1):
            for impl, results in runs.items():
                label = f"{impl}, {threads} thread(s)"
                print(label, flush=True)
                run = subprocess.run(
                    [str(exe), str(test), "--impl", impl, "--threads", str(threads),
                     "--nprobe", str(args.nprobe)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )
                config = re.search(r"^Config: .+$", run.stdout, re.MULTILINE)
                if config:
                    print(config[0], flush=True)
                match = RESULTS.search(run.stdout)
                if run.returncode or match is None:
                    raise SystemExit(f"Benchmark failed for {label}\n{run.stdout}")
                *timings, recall = map(float, match.groups())
                record = {"threads": threads, "seconds": dict(zip(STAGES, timings)),
                          "recall_at_10": recall}
                if impl == "customized":
                    record["profile_ms"] = profiling_times(run.stdout)
                results.append(record)

    path = Path(f"{dataset.name}-threads.json")
    data = {"dataset": dataset.name, "query_count": count, "nprobe": args.nprobe, "runs": runs}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
