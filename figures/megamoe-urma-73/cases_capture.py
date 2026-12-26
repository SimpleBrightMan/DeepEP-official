"""torchrun --standalone --nproc-per-node=4 cases_capture.py --model smoke

Run a single untimed URMA forward for each input. No warmup, benchmark or repeats.
"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import SymmBuffer, fp8_fp4_mega_moe, golden, transform_weights_for_mega_moe
from deep_ep_experimental.megamoe.api import StoreGroup
from deep_ep_experimental.megamoe.benchmark import inputs
from deep_ep_experimental.megamoe.reference import make_weights, quantize_input
from cases_matrix import MODELS, matrix


def device_weights(pairs, shared=False):
    ready = []
    for data, scale in pairs:
        w = torch.from_numpy(data).npu()
        if shared:
            w = w.view(torch.float8_e4m3fn)
        ready.append((w, torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu)))
    return transform_weights_for_mega_moe(*ready, shared=shared)


def prepare(case, rank):
    x, ids, wt = inputs(case.config(), rank, case.bs, case.routing, world=case.ep)
    digest = golden.digest(x, ids, wt)
    data = quantize_input(x) if case.input == "fp8" else (x, None)
    return data, ids, wt, digest


def capture(model, folder):
    if os.environ.get("DEEPEP_MEGAMOE_BACKEND") != "urma":
        raise ValueError("This suite requires DEEPEP_MEGAMOE_BACKEND=urma")
    ep, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    cases = [c for c in matrix() if c.model == model and c.ep == ep]
    assert len(cases) == 20 and len({(c.capacity, c.seed) for c in cases}) == 1
    first = cases[0]
    shape = first.config()["model"]
    hidden, inner = shape["hidden"], shape["intermediate_hidden"]
    local = shape["num_experts"] // ep
    raw = make_weights(local, hidden, inner, first.seed + rank)
    shared = make_weights(1, hidden, inner, first.seed + 100000, weight_bits=8) if shape["num_shared_experts"] else None
    batches = [prepare(c, rank) for c in cases]
    folder.mkdir(exist_ok=True, parents=True)
    if "DS41_PREPARE_DIR" in os.environ:
        gate = Path(os.environ["DS41_PREPARE_DIR"])
        (gate / f"ready-{rank}").touch()
        while not (gate / "run").exists():
            if not gate.exists() or os.getppid() == 1:
                raise SystemExit(130)
            time.sleep(0.05)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    assert (ep, rank) == (group.size(), group.rank())
    weights = device_weights(raw)
    extra = {}
    if shared is not None:
        sw = device_weights(shared, True)
        extra.update(shared_l1_weights=sw[0], shared_l2_weights=sw[1])
    del raw, shared
    buf = SymmBuffer(
        group,
        num_max_tokens_per_rank=first.capacity,
        ranks_per_node=ep,
        route_weight_before_quant=False,
        variable_token_counts=False,
        **shape,
    )
    try:
        for case, ((x, scale), ids, wt, digest) in zip(cases, batches, strict=True):
            bs = case.bs
            if rank == 0:
                print(f"[CASE] {case.case_id} {case.model} EP{ep} BS={bs} {case.routing} {case.input}", flush=True)
            activation = None
            if scale is None:
                activation = torch.from_numpy(x).to(device="npu", dtype=torch.bfloat16)
            else:
                buf.x[:bs].copy_(torch.from_numpy(x).npu().view(torch.float8_e4m3fn))
                buf.x_sf[:bs].copy_(torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu))
            buf.topk_idx[:bs].copy_(torch.from_numpy(ids))
            buf.topk_weights[:bs].copy_(torch.from_numpy(wt))
            buf.validate_inputs(bs, x=activation)
            y = torch.full((bs, hidden), float("nan"), device="npu", dtype=torch.bfloat16)
            counts = torch.zeros(local, device="npu", dtype=torch.int32)
            fp8_fp4_mega_moe(y, *weights, buf, x=activation, cumulative_local_expert_recv_stats=counts, **extra)
            torch.npu.synchronize()
            if buf.last_launched_backend != "urma" or buf.last_launched_ll:
                raise RuntimeError(f"Unexpected execution path in case {case.case_id}")
            path = folder / f"case-{case.case_id}-{rank}.npz"
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    y=y.cpu().view(torch.uint16).numpy(),
                    counts=counts.cpu().numpy(),
                    backend=buf.last_launched_backend,
                    ll=buf.last_launched_ll,
                    rank=rank,
                    case=json.dumps(asdict(case), sort_keys=True),
                    source_digest=digest,
                )
            tmp.replace(path)
            group.barrier(f"case_{case.case_id}")
            if rank == 0:
                print(f"[CAPTURED] {case.case_id} backend=urma ranks={ep}", flush=True)
    finally:
        buf.destroy()
    if "DS41_PREPARE_DIR" in os.environ:
        (gate / f"complete-{rank}").touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--output", type=Path, default=Path("cases_output"))
    args = p.parse_args()
    capture(args.model, args.output)
