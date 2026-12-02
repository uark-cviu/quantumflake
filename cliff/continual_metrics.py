from math import isfinite
from statistics import mean


def summarize_stages(stages):
    task_count = len(stages)
    if task_count < 2 or any(len(row) != i + 1 for i, row in enumerate(stages)):
        raise ValueError("Expected one triangular accuracy row per stage, for at least two stages")
    if any(not isfinite(value) or not 0 <= value <= 100 for row in stages for value in row):
        raise ValueError("Accuracies must be finite percentages")
    final = stages[-1]
    return {
        "MAA": mean(mean(row) for row in stages),
        "MFT": mean(row[i] for i, row in enumerate(stages)),
        "MFN": mean(final),
        "BWT": mean(final[i] - stages[i][i] for i in range(task_count - 1)),
        "AF": mean(max(row[i] for row in stages[i:]) - final[i] for i in range(task_count - 1)),
    }
