"""Check the published experiments offline. No training or network access."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean

RUNS = Path(__file__).resolve().parent / "runs"


def read(name):
    return json.loads((RUNS / name).read_text(encoding="utf-8"))


def check(actual, expected, label, tolerance=0):
    if not isclose(actual, expected, abs_tol=tolerance, rel_tol=0):
        raise ValueError(f"{label}: got {actual}, expected {expected}")


def captions():
    for folder, expected in (("blind", 79), ("shifted_01/ocr", 269)):
        common = set(range(320))
        for dx in (-12, 0, 12):
            rows = read(f"{folder}/words_{dx}.json")
            check(len(rows), 320, folder)
            if {r["i"] for r in rows} != set(range(320)):
                raise ValueError(f"Missing or duplicate drawing IDs in {folder}")
            common &= {r["i"] for r in rows if r["text"] == r["expected"]}
        check(len(common), expected, folder)
        print(f"{folder}: {len(common)}/320 correct at all three positions")


def both(words, first, second):
    # For each first question, ask "other" and "repeat" as separate branches.
    return sum(first[i] == words[i] and second[i][j] == words[1-i if j == 0 else i]
               for i in (0, 1) for j in (0, 1))


def dialogue():
    rows = read("dialog_01/test/readings.json")
    check(len(rows), 80, "dialogue scenes")
    scores = read("dialog_01/test/scores.json")["variants"]
    for key, metrics in scores.items():
        hits = 0
        for row in rows:
            pred = row[key]
            hits += both(row["expected_first"], [a["text"] for a in pred["first"]],
                         [[a["text"] for a in pair] for pair in pred["second"]])
        check(hits, metrics["two_turn"]["exact"], key)
        print(f"Dialogue {key}: {hits}/320 correct on both turns")

    folder = "dialog_phrases_01/paired"
    rows = read(f"{folder}/readings.json")
    scores = read(f"{folder}/scores.json")
    for group in ("composed", "synonyms"):
        for reader in ("original", "pixel", "text"):
            hits = 0
            for index in range(4):
                sample = rows[f"{group}_{index}"]
                pred = sample[reader]
                check(len(sample["expected"]), 40, group)
                hits += sum(both(*parts) for parts in zip(
                    sample["expected"], pred["first"], pred["second"], strict=True))
            check(hits, scores[group][reader]["both"]["exact"], reader)
            print(f"{group} / {reader}: {hits}/640 correct on both turns")


def fractions():
    report = read("fraction_first/report.json")
    questions = read("fraction_first/questions.json")
    check(len(questions), 424, "fraction count")
    for i in range(0, len(questions), 2):
        a, b, c, wide = questions[i]
        if not wide or questions[i+1] != [a, b, c, False] or a % c or b % c:
            raise ValueError(f"Bad fraction pair at index {i}")
    gold = [(a+b)//c if wide else a+b//c for a, b, c, wide in questions]
    for name, runs in report["runs"].items():
        # Per-question predictions were archived for the first seed only.
        outputs = read(f"fraction_first/{name}.json")
        correct = [p[1] == y for p, y in zip(outputs, gold, strict=True)]
        pairs = [a and b for a, b in zip(correct[::2], correct[1::2], strict=True)]
        for key, hits in (("answer", correct), ("pair", pairs)):
            check(100*mean(hits), runs[0][key], name, 0.0051)
            check(mean(run[key] for run in runs), report["mean"][name][key], name, 0.0051)
        print(f"{name}: {sum(correct)}/424, {sum(pairs)}/212 pairs (seed 123)")


def geometry():
    first = read("geometry_first/report.json")
    double = read("geometry_double/report.json")
    for name, runs in double["runs"].items():
        check(mean(s["correct"] for s in first["runs"][name]),
              first["mean"][name]["correct"], name, 0.0051)
        check(mean(s["near"]["correct"] for s in runs),
              double["mean"][name]["near"], name, 0.00051)
    report = read("geometry_precision/report.json")
    for key, runs in report["runs"].items():
        for scale, metrics in report["mean"][key].items():
            for run in runs:
                check(run[scale]["raw_mae"], run["1"]["raw_mae"], "raw height error")
            check(mean(r[scale]["near"] for r in runs), metrics["near"], key, 0.00001)
        print(f"{key}: near-line accuracy by precision:",
              [r["near"] for r in report["mean"][key].values()])


def geometry_arrays():
    import numpy as np

    report = read("geometry_precision/report.json")
    with np.load(RUNS / "geometry_double/examples.npz", allow_pickle=False) as data:
        rows = data["rows"]
    check(len(rows), 8004, "near-line test size")
    a, b, x, y, above = rows.T
    # Use units of 1/24 cell: all eighths and every true line height are exact.
    line = (a*(24-x) + b*x).astype(np.int64)
    point = (24*y).astype(np.int64)
    np.testing.assert_array_equal(line > point, above)
    check(int((line == point).sum()), 0, "ambiguous ground truth")
    for scale in (1, 2, 4, 8):
        unit = 24 // scale
        written = ((line + unit//2) // unit) * unit
        signs = np.sign(written-point) * np.sign(line-point)
        rates = [round(100*float(np.mean(signs == v)), 2) for v in (1, 0, -1)]
        print(f"1/{scale} cell, true line rounded: correct/tied/wrong (%) {rates}")
    for arm in ("coarse", "fine"):
        path = RUNS / f"geometry_precision/{arm}_paired.npz"
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["rows"], rows)
            for scale, stats in report["runs"][arm][0].items():
                answers = data[f"answers_{scale}"]
                check(100*float(np.mean(answers == above)), stats["near"], arm, 0.00051)


def checkpoints():
    import torch

    torch.set_num_threads(1)
    paths = [RUNS / "primer/xs.pt", RUNS / "shifted_01/xs.pt", RUNS / "dialog_01/dialog.pt"]
    for folder in ("dialog_phrases_01", "fraction_first", "geometry_first",
                   "geometry_double", "geometry_precision"):
        paths.extend(sorted((RUNS / folder).glob("*.pt")))
    check(len(paths), 23, "checkpoint count")
    for path in paths:
        state = torch.load(path, weights_only=True, map_location="cpu")
        if not state or not all(torch.is_tensor(t) and torch.isfinite(t).all() for t in state.values()):
            raise ValueError(f"Invalid state dictionary: {path}")
    print(f"Loaded {len(paths)} finite state dictionaries on CPU")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", action="store_true", help="Check paired arrays (NumPy)")
    parser.add_argument("--models", action="store_true", help="Load all checkpoints on CPU (PyTorch)")
    args = parser.parse_args()
    captions()
    dialogue()
    fractions()
    geometry()
    if args.geometry:
        geometry_arrays()
    if args.models:
        checkpoints()
    print("Checks passed.")
