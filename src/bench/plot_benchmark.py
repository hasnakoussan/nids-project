
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

SOURCE = Path("work/bench/results/benchmark_r3_summary.csv")
OUTPUT = Path("work/bench/figures")

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SOURCE)

assert len(df) == 12

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 12,
    "axes.grid": True,
    "grid.alpha": 0.3
})


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT / filename, dpi=300)
    plt.close()
    print(f"[OK] {filename}")


# 1. Execution time
plt.figure()

for workers in [1, 2, 3]:
    data = df[df["workers"] == workers].sort_values("percent")

    plt.plot(
        data["percent"],
        data["median_seconds"],
        marker="o",
        label=f"{workers} worker(s)"
    )

plt.title("Spark scoring execution time")
plt.xlabel("Dataset size (%)")
plt.ylabel("Median execution time (seconds)")
plt.xticks([10, 25, 50, 100])
plt.legend()

save_plot("01_execution_time.png")


# 2. Speedup
plt.figure()

for percent in [10, 25, 50, 100]:
    data = df[df["percent"] == percent].sort_values("workers")

    plt.plot(
        data["workers"],
        data["speedup"],
        marker="o",
        label=f"{percent}% dataset"
    )

plt.plot(
    [1, 2, 3],
    [1, 2, 3],
    linestyle="--",
    label="Ideal speedup"
)

plt.title("Spark scoring speedup")
plt.xlabel("Number of workers")
plt.ylabel("Speedup")
plt.xticks([1, 2, 3])
plt.legend()

save_plot("02_speedup.png")


# 3. Parallel efficiency
plt.figure()

for percent in [10, 25, 50, 100]:
    data = df[df["percent"] == percent].sort_values("workers")

    plt.plot(
        data["workers"],
        data["efficiency_percent"],
        marker="o",
        label=f"{percent}% dataset"
    )

plt.axhline(
    100,
    linestyle="--",
    label="Ideal efficiency"
)

plt.title("Parallel efficiency")
plt.xlabel("Number of workers")
plt.ylabel("Efficiency (%)")
plt.xticks([1, 2, 3])
plt.legend()

save_plot("03_efficiency.png")


# 4. Throughput
plt.figure()

for workers in [1, 2, 3]:
    data = df[df["workers"] == workers].sort_values("percent")

    plt.plot(
        data["percent"],
        data["throughput_rows_sec"],
        marker="o",
        label=f"{workers} worker(s)"
    )

plt.title("Spark scoring throughput")
plt.xlabel("Dataset size (%)")
plt.ylabel("Network flows per second")
plt.xticks([10, 25, 50, 100])
plt.legend()

save_plot("04_throughput.png")


# 5. Amdahl's law on the full dataset
plt.figure()

data = df[df["percent"] == 100].sort_values("workers")

p = data["parallel_fraction"].iloc[0]

plt.plot(
    data["workers"],
    data["speedup"],
    marker="o",
    label="Measured speedup"
)

plt.plot(
    data["workers"],
    data["amdahl_speedup"],
    marker="s",
    linestyle="--",
    label=f"Amdahl model (p={p:.2%})"
)

plt.plot(
    [1, 2, 3],
    [1, 2, 3],
    linestyle=":",
    label="Ideal speedup"
)

plt.title("Measured speedup vs Amdahl's law")
plt.xlabel("Number of workers")
plt.ylabel("Speedup")
plt.xticks([1, 2, 3])
plt.legend()

save_plot("05_amdahl_law.png")

print("\n[OK] All benchmark figures generated")
print("Output directory:", OUTPUT)
