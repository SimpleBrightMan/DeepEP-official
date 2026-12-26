"""DS4.1 end-to-end useful HBM bytes and GEMM FLOPs from saved performance runs only."""

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
H, INNER, E, K, S, SEED = 5120, 2304, 384, 6, 1, 1234
HBM_BYTES_PER_US = 4_000_000
FLOPS_PER_US = 865_000_000


def routes(ep, bs, rank, pattern):
    """Replay just the expert IDs from benchmark.inputs and the skewed sweeps."""
    local = E // ep
    if pattern == "balanced":
        idx = rank * bs * K + np.arange(bs * K)
        return (idx % ep) * local + (idx // ep) % local
    rng = np.random.default_rng(SEED + rank * 1009 + bs * 17)
    if pattern in ("zipf", "zipf_s1.1"):
        perm = np.random.default_rng(SEED + 42).permutation(E)
        p = np.empty(E)
        p[perm] = np.arange(1, E + 1, dtype=float) ** -1.1
    else:
        if pattern == "tail_hot_w5":
            hot = [r * local + j for r in range(ep) for j in range(local - 8, local)]
        elif pattern in ("hotspot", "hotspot_top8"):
            assert pattern != "hotspot_top8" or ep == 8
            owners = {4: (0, 1, 2, 3), 8: (0, 3, 5, 7)}[ep]
            hot = [r * local + j for r in owners for j in (2, 19)]
        else:
            raise ValueError(pattern)
        p = np.full(E, 0.55 / (E - len(hot)))
        p[hot] = 0.45 / len(hot)
    p /= p.sum()
    return np.concatenate([rng.choice(E, size=K, replace=False, p=p) for _ in range(bs)])


@lru_cache(maxsize=None)
def budget(ep, bs, pattern):
    # Total over participating ranks, then divide by EP to use single-card peaks.
    counts = np.zeros(E, dtype=np.int64)
    remote = 0
    for r in range(ep):
        ids = routes(ep, bs, r, pattern)
        counts += np.bincount(ids, minlength=E)
        remote += int(np.sum(ids // (E // ep) != r))
    active = int(np.count_nonzero(counts))
    assert counts.sum() == ep * bs * K
    x = H + H // 32
    act = INNER + INNER // 32
    y = 2 * H
    wr = (3 * H * INNER) * (1 / 2 + 1 / 32) * active / ep
    ws = (3 * H * INNER) * (1 + 1 / 32) * S
    routed_io = bs * K * (x + 2 * act + y)
    shared_io = bs * S * (x + 8 * INNER + 2 * act + y)
    dispatch = 2 * bs * K * x
    combine = 2 * remote * y / ep
    reduce = bs * (K + S + 1) * y
    gmm = wr + ws + routed_io + shared_io
    comm = dispatch + combine + reduce
    return dict(
        active_experts=active,
        max_expert_rows=int(counts.max()),
        remote_rows=remote,
        weight_bytes_per_rank=int(wr + ws),
        gmm_act_io_bytes_per_rank=int(routed_io + shared_io),
        gmm_bytes_per_rank=int(gmm),
        dispatch_bytes_per_rank=int(dispatch),
        combine_bytes_per_rank=int(combine),
        reduce_bytes_per_rank=int(reduce),
        comm_reduce_bytes_per_rank=int(comm),
        hbm_bytes_per_rank=int(gmm + comm),
        flops_per_rank=6 * H * INNER * bs * (K + S),
    )


def record(series, r, kind, method, latency):
    ep, bs = int(r["ep"]), int(r["bs"])
    route = r.get("routing", r.get("route"))
    book = budget(ep, bs, route)
    duration = float(latency)
    return dict(
        series=series,
        ep=ep,
        capacity=int(r["capacity"]),
        bs=bs,
        routing=route,
        backend=kind,
        metric=method,
        us=duration,
        mbu_pct=round(100 * book["hbm_bytes_per_rank"] / HBM_BYTES_PER_US / duration, 2),
        mfu_pct=round(100 * book["flops_per_rank"] / FLOPS_PER_US / duration, 2),
        **book,
    )


def read_csv(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def reports():
    for row in read_csv(HERE / "pr_comparison.csv"):
        for key, tag in (("base", "URMA b610915"), ("pr", "URMA dee731d")):
            yield record("pr", row, tag, "mean", row[key + "_mean_us"])
    for name, file in [("sweep", HERE / "paired.csv"), ("recheck", HERE / "recheck/paired.csv")]:
        for row in read_csv(file):
            for key, tag in (("mte", "MTE"), ("urma", "URMA"), ("auto", "LL")):
                if key == "auto" and not row["auto_p50_us"]:
                    continue
                if key == "auto":
                    assert row["auto_backend"] == "ll"
                yield record(name, row, tag, "p50_max", row[key + "_p50_us"])


if __name__ == "__main__":
    records = list(reports())
    assert len(records) == 606
    assert len({tuple(r[k] for k in ("series", "ep", "capacity", "bs", "routing", "backend")) for r in records}) == len(
        records
    )
    assert all(r["us"] > 0 and r["mbu_pct"] > 0 and r["mfu_pct"] > 0 for r in records)
    with (HERE / "utilization.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for name in ("pr", "sweep", "recheck"):
        subset = [r for r in records if r["series"] == name]
        print(
            name,
            len(subset),
            "max MBU",
            max(r["mbu_pct"] for r in subset),
            "max MFU",
            max(r["mfu_pct"] for r in subset),
        )
