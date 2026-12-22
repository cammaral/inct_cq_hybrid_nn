import argparse

from run_degree_q8_l6 import (
    SEEDS,
    create_config,
    runner_options,
    execute
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--slot",
        type=int,
        choices=[0, 1]
    )

    parser.add_argument(
        "--prepare",
        action="store_true"
    )

    args = parser.parse_args()

    degree = 1

    options = runner_options()

    if args.prepare:

        for seed in SEEDS:
            path, cfg = create_config(degree, seed)

        print("\n10 configurations validated.")
        print("\n===== DEGREE 1 =====")

        path, cfg = create_config(degree, SEEDS[0])
        print(path.read_text())

        return

    if args.slot is None:
        parser.error("--slot is required")

    seeds = SEEDS[args.slot::2]

    print(f"Worker: {args.slot}", flush=True)
    print(f"Degree: {degree}", flush=True)
    print(f"Seeds: {seeds}", flush=True)

    # Smoke test isolado.
    execute(
        degree,
        seeds[0],
        options,
        smoke=True
    )

    print("\nSMOKE TEST PASSED", flush=True)

    for seed in seeds:

        execute(
            degree,
            seed,
            options
        )

    print(
        f"\nWORKER {args.slot} COMPLETED",
        flush=True
    )


if __name__ == "__main__":
    main()

