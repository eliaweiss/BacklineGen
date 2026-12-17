"""Several Stable Audio 3 generations in one process, so the models load once.

Runs with Stable Audio 3's own Python (not BacklineGen's; it must not import backlinegen):

    <sa3>/.venv/bin/python sa3_batch.py <sa3 optimized/mlx dir> '<jobs json>'

jobs: [{"prompt": ..., "seed": ..., "seconds": ..., "out": "/abs/path.wav"}, ...]; a job with
"init_audio" (44.1 kHz 16-bit wav) and "init_noise_level" re-plays that audio (audio-to-audio).
Each job runs sa3_mlx.main() with the matching command line; the model loaders are memoised, so
the text encoder, DiT and decoder are read from disk once for the whole batch. Prints
"SA3_DONE <seconds> <out>" after each file.
"""

import contextlib
import functools
import io
import json
import sys
import time


def main() -> None:
    sa3_dir, jobs = sys.argv[1], json.loads(sys.argv[2])
    sys.path.insert(0, f"{sa3_dir}/scripts")
    import sa3_mlx as m

    m.load_dit = functools.lru_cache(maxsize=None)(m.load_dit)
    m.load_decoder = functools.lru_cache(maxsize=None)(m.load_decoder)
    m.load_conditioner_from_npz = functools.lru_cache(maxsize=None)(m.load_conditioner_from_npz)

    class _T5:  # T5Gemma.from_npz, memoised
        from_npz = staticmethod(functools.lru_cache(maxsize=None)(m.T5Gemma.from_npz))

    m.T5Gemma = _T5
    for job in jobs:
        t = time.perf_counter()
        sys.argv = ["sa3_mlx.py", "--prompt", job["prompt"], "--dit", job.get("dit", "sm-music"),
                    "--decoder", job.get("decoder", "same-s"), "--seconds", str(job["seconds"]),
                    "--seed", str(job["seed"]), "--out", job["out"], "--no-free-models"]
        if job.get("init_audio"):  # audio-to-audio: re-play this audio in the prompt's sound
            sys.argv += ["--init-audio", job["init_audio"], "--init-noise-level", str(job["init_noise_level"])]
        with contextlib.redirect_stdout(io.StringIO()):
            m.main()
        print(f"SA3_DONE {time.perf_counter() - t:.1f} {job['out']}", flush=True)


if __name__ == "__main__":
    main()
