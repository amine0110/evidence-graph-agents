"""H1d reference: Gemma 4 12B zero-shot stance with llama.cpp, timed on the cluster GPU.

Same GGUF (gemma-4-12B-it-qat-UD-Q4_K_XL), same server settings (all layers on the GPU, flash
attention, 8-bit KV cache, continuous batching, JSON-schema answers) and same prompt as the
DisStance v2 evaluation (disstance_v2/run_llm_local.py and llm_run.py, copied unchanged next to
this run). Times the first --n pairs at each --parallel value; the server start is not timed.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--server", required=True)
    p.add_argument("--gguf", required=True)
    p.add_argument("--disstance-dir", required=True, help="copy of disstance_v2 with data/eval_pairs.csv")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--parallel", type=int, nargs="+", default=[8, 32])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    sys.path.insert(0, a.disstance_dir)
    from run_llm_local import start_server
    res = []
    for par in a.parallel:
        log = Path(a.out).with_suffix(f".server_p{par}.log")
        proc = start_server(a.server, a.gguf, 8090, par, 1024, log)
        try:
            suffix = f"_h1d_p{par}"
            pred = Path(a.disstance_dir) / "preds" / f"llm_stance_gemma4-12b{suffix}.jsonl"
            pred.unlink(missing_ok=True)
            cmd = [sys.executable, str(Path(a.disstance_dir) / "llm_run.py"), "--task", "stance", "--slug", "gemma4-12b",
                   "--model-name", Path(a.gguf).name, "--url", "http://127.0.0.1:8090/v1/chat/completions",
                   "--parallel", str(par), "--force-json", "--no-think", "--limit", str(a.n), "--suffix", suffix]
            t0 = time.time(); subprocess.run(cmd, check=True); secs = time.time() - t0
        finally:
            proc.terminate(); proc.wait(timeout=60)
        n = sum(1 for _ in open(pred))
        res.append({"system": "Gemma 4 12B zero-shot (llama.cpp, Q4 QAT)", "parallel": par, "n": n,
                    "seconds": round(secs, 2), "pairs_per_second": round(n / secs, 2)})
        print(json.dumps(res[-1]), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
