"""200 independent URMA comparisons using the repository's CPU Golden."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from deep_ep_experimental.megamoe import golden
from deep_ep_experimental.megamoe.benchmark import load_config

MODELS = ("smoke", "model_1", "deepseek_v4_1", "deepseek_v4_pro", "deepseek_v4_pro_shared1")


@dataclass(frozen=True)
class Case:
    case_id: int
    model: str
    ep: int
    seed: int
    bs: int
    capacity: int
    routing: str
    input: str

    def config(self):
        return dict(load_config(self.model), seed=self.seed, route_weight_before_quant=False)

    def contract(self):
        return golden.contract(
            self.config(), self.ep, self.bs, self.input, self.routing, 0, capacity=self.capacity, panel=False
        )

    def prepare(self, directory, workers):
        spec = golden.prepare(
            self.config(),
            self.ep,
            self.bs,
            list(range(self.ep)),
            directory,
            input_kind=self.input,
            routing=self.routing,
            check_tokens=0,
            workers=workers,
            chunk_tokens=512,
            capacity=self.capacity,
            panel=False,
        )
        assert self.contract() == spec


def matrix():
    result = []
    for m, model in enumerate(MODELS):
        cfg = load_config(model)
        sizes = [1, 3, 7, 8, 15, 16, 17, 27, 32, 63, 64, 96, 127, 128, 129, 255, 2047, 2048, 2049, 4096]
        if model == "smoke":
            sizes = [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 47, 63, 64, 65, 95, 96]
        if model == "deepseek_v4_1":
            sizes = [1, 7, 16, 17, 27, 32, 63, 64, 96, 127, 128, 129, 256, 512, 2047, 2048, 2049, 8192, 12288, 16384]
        assert set(cfg["bs_values"]) <= set(sizes)
        for ep in (4, 8):
            # One fixed weight set per group. inputs() salts the activation RNG by rank and BS.
            seed = 40000000 + (m * 2 + ep // 4) * 1000000
            if ep == 8 and model in ("model_1", "deepseek_v4_1", "deepseek_v4_pro_shared1"):
                seed = cfg["seed"]
            for i, bs in enumerate(sizes):
                routing = ("balanced", "skewed", "random")[i % 3]
                if bs in cfg["bs_values"] or bs in (2047, 2048, 2049):
                    routing = "balanced"
                kind = "bf16" if model == "smoke" and i % 2 == 0 and bs not in cfg["bs_values"] else "fp8"
                result.append(Case(len(result) + 1, model, ep, seed, bs, max(sizes), routing, kind))
    assert len(result) == len({(c.model, c.ep, c.bs) for c in result}) == 200
    assert len({c.seed + c.bs + r * 1009 for c in result for r in range(c.ep)}) == sum(c.ep for c in result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--golden", type=Path, default=Path("golden200"))
    args = p.parse_args()
    cases = matrix()
    if args.prepare is None:
        # Start long references first. Interleave the groups to keep peak memory bounded.
        for case in sorted(cases, key=lambda c: -c.bs * c.ep * (c.model != "smoke")):
            print(case.case_id)
    else:
        c = cases[args.prepare - 1]
        assert c.case_id == args.prepare
        print(asdict(c), flush=True)
        c.prepare(args.golden, args.workers)
        print("GOLDEN_OK", c.case_id, flush=True)
