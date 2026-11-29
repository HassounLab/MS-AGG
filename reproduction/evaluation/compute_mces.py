import json, math, pickle, random, sys, os
from pathlib import Path
from multiprocessing import Pool
import numpy as np

here = Path.cwd()
r = Path(os.environ["MSAGG_DATA_ROOT"])
pools = ["mass", "formula", "decoy", "sv_pubchem", "sv_decoy"]


def methods(p):
    return ["point", "rankproduct", "rrf", "borda"] + [
        "pair_" + str(s) for s in [0, 1, 42, 2024]
    ]


def data(p, method):
    with np.load(f"{p}_{method}.npz") as z:
        ids = z["ids"]
        rank = z["rank"]
        top = z["top"].tolist()
        ref = z["ref"].tolist()
    assert (
        len(set(ids.tolist()))
        == len(ids)
        == [17556, 17556, 16812, 46042, 45132][pools.index(p)]
    )
    return ids, rank, zip(top, ref)


def prepare():
    for sv, name in [(False, "gym"), (True, "sv")]:
        cache = {}
        if sv:
            path = r / "distances/spectraverse/cache.pkl"
            for (ref, top), v in (
                pickle.load(path.open("rb")) if path.exists() else {}
            ).items():
                if np.isfinite(v) and v >= 0:
                    cache[(top, ref)] = min(15.0, v)
            for f in (r / "distances/spectraverse").glob(
                "*/*/seed_*/pair_results.json"
            ):
                for row in json.loads(f.read_text()):
                    if not row["fallback"]:
                        cache.setdefault(tuple(row["pair"]), row["value"])
        else:
            for p in pools[:3]:
                path = r / f"massspecgym/{p}_updated_mces_cache.pkl"
                for pair, v in (
                    pickle.load(path.open("rb")) if path.exists() else {}
                ).items():
                    if np.isfinite(v) and v >= 0:
                        cache[pair] = v
        pairs = set()
        for p in pools:
            if p.startswith("sv_") != sv:
                continue
            for method in methods(p):
                _, rank, structs = data(p, method)
                pairs.update(pair for k, pair in zip(rank, structs) if k != 1)
        kept = {p: cache[p] for p in pairs if p in cache}
        todo = sorted(pairs - kept.keys())
        random.Random(17).shuffle(todo)
        pickle.dump(kept, open(name + "_cached.pkl", "wb"))
        pickle.dump(todo, open(name + "_todo.pkl", "wb"))
        print(name, len(pairs), "cached", len(kept), "new", len(todo), flush=True)


def solve(task):
    from myopic_mces.myopic_mces import MCES
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    sv, (top, ref) = task
    opts = {"threads": 1, "msg": False}
    if sv:
        opts["timeLimit"] = 30
    try:
        a, b = (ref, top) if sv else (top, ref)
        v = float(
            MCES(
                a,
                b,
                threshold=15,
                i=0,
                solver="PULP_CBC_CMD",
                solver_options=opts,
                always_stronger_bound=True,
                catch_errors=False,
            )[1]
        )
        if v < 0 or not math.isfinite(v):
            raise ValueError(v)
    except Exception as ex:
        if not sv:
            raise
        return [top, ref, 15.0, str(ex)]
    return [top, ref, min(15.0, v) if sv else v, None]


def run(idx):
    sv = idx >= 32
    name = "sv" if sv else "gym"
    todo = pickle.load(open(name + "_todo.pkl", "rb"))[idx % 32 :: 32]
    out = Path(f"dist-{idx}.jsonl")
    done = (
        {tuple(json.loads(l)[:2]) for l in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    with Pool(6) as workers, out.open("a", buffering=1) as f:
        for row in workers.imap_unordered(
            solve, [(sv, p) for p in todo if p not in done], chunksize=1
        ):
            f.write(json.dumps(row) + "\n")


def report():
    results = {}
    for sv, name in [(False, "gym"), (True, "sv")]:
        cache = pickle.load(open(name + "_cached.pkl", "rb"))
        fallback = set()
        for idx in range(32 * sv, 32 * sv + 32):
            for line in Path(f"dist-{idx}.jsonl").read_text().splitlines():
                top, ref, v, err = json.loads(line)
                cache[(top, ref)] = v
                if err is not None:
                    fallback.add((top, ref))
        for p in pools:
            if p.startswith("sv_") != sv:
                continue
            results[p] = {}
            baseids = None
            for method in methods(p):
                ids, rank, pairs = data(p, method)
                if baseids is None:
                    baseids = ids
                assert np.array_equal(baseids, ids)
                pairs = list(pairs)
                ms = [0 if k == 1 else cache[pair] for k, pair in zip(rank, pairs)]
                results[p][method] = dict(
                    n=len(ids),
                    metrics=[float((rank <= k).mean() * 100) for k in [1, 5, 20]]
                    + [float(np.mean(ms))],
                    fallback_queries=int(
                        sum(k != 1 and pair in fallback for k, pair in zip(rank, pairs))
                    ),
                )
    Path("metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "report":
        report()
    else:
        run(int(sys.argv[1]))
