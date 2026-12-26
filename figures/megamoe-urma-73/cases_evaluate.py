"""Compare every rank of every independent URMA case to the repository CPU Golden."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from deep_ep_experimental.megamoe import golden
from deep_ep_experimental.megamoe.benchmark import inputs
from deep_ep_experimental.megamoe.reference import error_metrics, row_relative_rmse
from cases_matrix import matrix


def compare_rank(case, rank, directory, output):
    config = case.config()
    expected, counts, indices = golden.load(directory, case.contract(), rank)
    path = output / f"case-{case.case_id}-{rank}.npz"
    with np.load(path, allow_pickle=False) as saved:
        assert json.loads(str(saved["case"])) == asdict(case)
        assert str(saved["backend"]) == "urma" and not bool(saved["ll"]) and int(saved["rank"]) == rank
        digest = str(saved["source_digest"])
        assert digest == golden.digest(*inputs(config, rank, case.bs, case.routing, world=case.ep))
        actual = (saved["y"].astype(np.uint32) << 16).view(np.float32)
        equal = np.array_equal(saved["counts"], counts)
    assert np.array_equal(indices, np.arange(case.bs)) and actual.shape == expected.shape
    criteria = golden.compare(actual, expected)
    stats = error_metrics(actual, expected)
    peak = row_relative_rmse(actual, expected) if stats["finite"] else None
    return dict(
        rank=rank,
        digest=digest,
        finite=bool(stats["finite"]),
        counts_equal=bool(equal),
        max_abs=stats["max_abs"],
        max_mixed=criteria["max_mixed_error"],
        bad_elements=criteria["bad_elements"],
        elements=criteria["elements"],
        rank_rmse=stats["relative_rmse"],
        worst_token_rmse=peak,
        passed=bool(criteria["passed"] and stats["finite"] and equal and stats["relative_rmse"] < 0.02),
    )


def evaluate(case, directory, output):
    ranks = [compare_rank(case, r, directory, output) for r in range(case.ep)]
    finite = all(r["finite"] for r in ranks)
    combined = hashlib.sha256("".join(r["digest"] for r in ranks).encode()).hexdigest()
    row = dict(
        **asdict(case),
        backend="urma",
        forwards=1,
        checked_ranks=len(ranks),
        tokens_checked=case.bs * case.ep,
        elements=sum(r["elements"] for r in ranks),
        bad_elements=sum(r["bad_elements"] for r in ranks),
        expert_counts_equal=all(r["counts_equal"] for r in ranks),
        finite=finite,
        passed=all(r["passed"] for r in ranks),
        input_sha256=combined,
    )
    for name in ("max_abs", "max_mixed", "rank_rmse", "worst_token_rmse"):
        row[name] = max(r[name] for r in ranks) if finite else None
    return dict(row=row, ranks=ranks)


def summary(results, dest):
    cases = matrix()
    rows = []
    fingerprints = set()
    for case in cases:
        block = json.loads((results / f"{case.case_id}.json").read_text())
        row, ranks = block["row"], block["ranks"]
        assert all(row[k] == v for k, v in asdict(case).items())
        assert row["checked_ranks"] == len(ranks) == case.ep
        assert row["tokens_checked"] == case.ep * case.bs
        assert row["elements"] == case.ep * case.bs * case.config()["model"]["hidden"]
        assert row["backend"] == "urma" and row["forwards"] == 1
        assert row["passed"] == all(r["passed"] for r in ranks)
        for r in ranks:
            assert r["digest"] not in fingerprints
            fingerprints.add(r["digest"])
        rows.append(row)
    assert len(rows) == len({r["input_sha256"] for r in rows}) == 200
    assert len(fingerprints) == 1200
    with dest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Cases",
        len(rows),
        "passed",
        sum(r["passed"] for r in rows),
        "tokens",
        sum(r["tokens_checked"] for r in rows),
        "elements",
        sum(r["elements"] for r in rows),
    )
    if not all(r["passed"] for r in rows):
        raise SystemExit("Precision failures present")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=int)
    p.add_argument("--golden", type=Path, default=Path("golden200"))
    p.add_argument("--output", type=Path, default=Path("cases_output"))
    p.add_argument("--results", type=Path, default=Path("cases_results"))
    p.add_argument("--csv", type=Path, default=Path("accuracy_cases.csv"))
    args = p.parse_args()
    if args.case is not None:
        c = matrix()[args.case - 1]
        assert c.case_id == args.case
        args.results.mkdir(parents=True, exist_ok=True)
        data = evaluate(c, args.golden, args.output)
        tmp = args.results / f"{c.case_id}.tmp"
        tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
        tmp.replace(tmp.with_suffix(".json"))
        print("PASS" if data["row"]["passed"] else "FAIL", c.case_id, data["row"]["rank_rmse"], flush=True)
    else:
        summary(args.results, args.csv)
