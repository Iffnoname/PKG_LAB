import argparse

from benchmark import BenchmarkConfig, format_report, run_benchmark, save_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--segments", type=int, default=100_000)
    parser.add_argument("--circles", type=int, default=50_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--csv", default="benchmark.csv")
    parser.add_argument("--charts", default="")
    args = parser.parse_args()
    config = BenchmarkConfig(segments=args.segments, circles=args.circles, repeats=args.repeats)
    report = run_benchmark(config, lambda f, m: print(f"{f * 100:5.1f}%  {m}"))
    print(format_report(report))
    save_csv(report, args.csv)
    if args.charts:
        from plots import save_charts

        for path in save_charts(report, args.charts):
            print(path)


if __name__ == "__main__":
    main()
