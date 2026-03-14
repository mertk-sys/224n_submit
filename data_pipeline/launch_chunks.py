import argparse
from mosa.data_pipeline.load_training_data import (
    load_financebench_train, load_qasper_train, load_longhealth_train,
)
from mosa.data_pipeline.trace_scheduler import get_num_chunks


def main():
    parser = argparse.ArgumentParser(description="Generate chunk commands")
    parser.add_argument("--benchmark",
                        choices=["financebench", "qasper", "longhealth", "all"],
                        default="all")
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=1)
    args = parser.parse_args()

    benchmarks = []
    if args.benchmark in ("financebench", "all"):
        benchmarks.append(("financebench", "financebench"))
    if args.benchmark in ("qasper", "all"):
        benchmarks.append(("qasper", "qasper"))
    if args.benchmark in ("longhealth", "all"):
        benchmarks.append(("longhealth", "longhealth"))

    for bm_arg, bm_name in benchmarks:
        if bm_arg == "financebench":
            train, _ = load_financebench_train(max_examples=args.max_examples)
            n = len(train)
        elif bm_arg == "qasper":
            n = len(load_qasper_train(max_examples=args.max_examples))
        elif bm_arg == "longhealth":
            train, _ = load_longhealth_train()
            if args.max_examples:
                train = train[:args.max_examples]
            n = len(train)

        num_chunks = get_num_chunks(n, args.chunk_size)

        print(f"\n{'='*65}")
        print(f"  {bm_arg}: {n} examples, {num_chunks} chunks of {args.chunk_size}")
        print(f"{'='*65}")

        extra = ""
        if args.max_examples:
            extra += f" --max-examples {args.max_examples}"
        if args.n_samples > 1:
            extra += f" --n-samples {args.n_samples}"

        for i in range(num_chunks):
            start = i * args.chunk_size
            end = min(start + args.chunk_size, n)
            print(f"# Chunk {i} (questions {start}-{end-1}):")
            print(f"python -m mosa.data_pipeline.run_trace_gen "
                  f"--benchmark {bm_arg} --chunk {i} "
                  f"--chunk-size {args.chunk_size}{extra}")
            print()


if __name__ == "__main__":
    main()
