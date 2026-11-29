"""Verify canonical versus naive consolidation in actual closed-loop simulation."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import torch
    from evaluation.response import Assay
    from humanoid.provenance import archive_source, sha256, write_json

    torch.set_num_threads(4)
    read = lambda p: json.loads(p.read_text())  # noqa: E731
    if sha256(args.actor) != read(args.study / "manifest.json")["actor_sha256"]:
        raise ValueError("Actor changed")
    bank = read(args.study / "validation_bank.json")
    coeff = read(args.study / "summary.json")["coefficients"]["response"]
    args.output.mkdir(parents=True, exist_ok=False)
    archive_source(args.output)
    results = {}
    try:
        for name, model in (
            ("explicit_pd", {"mode": "explicit_pd", "delay_steps": [0, 0]}),
            (
                "delay_speed",
                {"mode": "explicit_pd", "delay_steps": [2, 2], "no_load_speed_rad_s": 20.0},
            ),
        ):
            print("integrity", name, flush=True)
            assay = Assay(model, torch.jit.load(str(args.actor)).eval())
            try:
                teacher = assay.rollout(bank, teacher_scale=1.0)
                naive = assay.rollout(bank, coeff=coeff, reconstruct="naive")
                canonical = assay.rollout(bank, coeff=coeff, reconstruct=True)
                results[name] = {
                    "naive_max_response_error": float(
                        np.max(np.abs(naive["response"] - teacher["response"]))
                    ),
                    "canonical_max_response_error": float(
                        np.max(np.abs(canonical["response"] - teacher["response"]))
                    ),
                    "canonical_response_bitwise_equal": bool(
                        np.array_equal(canonical["response"], teacher["response"])
                    ),
                }
                if not results[name]["canonical_response_bitwise_equal"]:
                    raise ValueError("Canonical full-policy execution changed the response")
            finally:
                assay.env.close()
        write_json(args.output / "summary.json", results)
        write_json(args.output / "status.json", {"completed": True})
    except BaseException as error:
        write_json(
            args.output / "status.json",
            {"completed": False, "error": str(error), "results": results},
        )
        raise


if __name__ == "__main__":
    main()
