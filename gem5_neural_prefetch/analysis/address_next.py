"""Build offline next-access labels. Nothing in this pass is a predictor input."""

from concurrent.futures import ThreadPoolExecutor
from subprocess import run

from frozen_indicator import CACHE, RAW, inputs, load


def main():
    p, key = load()
    out = RAW / "address"
    out.mkdir(exist_ok=True)
    exe = out / "next"
    run(
        ["c++", "-std=c++17", "-O3", "-Wall", "-Werror", "analysis/address_next.cc", "-o", exe],
        check=True,
    )

    def task(row):
        w = row["window"]
        (out / w).mkdir(exist_ok=True)
        run(
            [
                exe,
                RAW / "m11" / w / "load.bin",
                inputs(w)["anchors.bin"],
                CACHE / key / w / "gate.u8",
                str(p["horizon"] * row["period"]),
                out / w / "next.bin",
            ],
            check=True,
        )
        print(w, flush=True)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(task, p["windows"]))


if __name__ == "__main__":
    main()
