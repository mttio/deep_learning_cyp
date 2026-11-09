#!/usr/bin/env python3
"""Generate K conformers per molecule for the EXISTING splits, without changing them.

Run prepare_data.py first. This script reads data/{regression,classification}/{train,val,test}.csv
and, for every unique molecule, writes <out>/<key>.npz containing:

    z            [N]        atomic numbers (same atom order as data/conformers/<key>.npz)
    pos          [K, N, 3]  conformer coordinates
    n_generated  scalar     how many of the K conformers are distinct (1..K)

Conformer 0 is always the original conformer from data/conformers/<key>.npz, so evaluating on
index 0 reproduces the single-conformer baseline exactly. Conformers 1..K-1 are new embeddings
made with the same atom_jepa protocol as prepare_data.py (ETKDGv3 + MMFF94), using seed + 1 so
they differ from the original. If they cannot be embedded, the original is repeated so every
file still has shape [K, N, 3]; n_generated is then 1 and the molecule is listed in report.csv.

Splits are never recomputed here: prepare_data.py drops molecules whose conformers fail BEFORE
splitting, so regenerating the dataset with more conformers could silently change the splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from atom_jepa.conformers import smiles_to_samples

TASKS = ['regression', 'classification']
SPLITS = ['train', 'val', 'test']


def kabsch_rmsd(a, b):
    """RMSD between two [N, 3] coordinate sets after optimal rotation and translation.
    Atoms are matched by index, so symmetric groups can make this an overestimate."""
    a, b = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ vt) < 0:  # Exclude reflections.
        s[-1] = -s[-1]
    msd = ((a * a).sum() + (b * b).sum() - 2 * s.sum()) / len(a)
    return float(np.sqrt(max(msd, 0.)))


def generate(job):
    key, smiles, original_dir, out_dir, k, seed, mmff_max_iters = job
    original = Path(original_dir) / f'{key}.npz'
    path = Path(out_dir) / f'{key}.npz'
    if not original.exists():
        return key, 0, float('nan'), f'missing original conformer {original}'
    with np.load(original) as d:
        z0, pos0 = d['z'], d['pos'].astype(np.float32)
    error = ''
    if path.exists():  # Resume: reuse finished files.
        with np.load(path) as d:
            pos, n = d['pos'], int(d['n_generated'])
    else:
        extra = []
        if k > 1:
            try:
                samples = smiles_to_samples(smiles, num_conformers=k - 1, seed=seed + 1,
                                            mmff_max_iters=mmff_max_iters)
                for sample in samples:
                    if not np.array_equal(sample['atomic_numbers'].numpy(), z0):
                        raise ValueError('atom order differs from the original conformer')
                extra = [sample['node_coordinates'].numpy() for sample in samples]
            except Exception as exc:
                error, extra = str(exc), []
        n = 1 + len(extra)
        pos = np.stack([pos0] + extra + [pos0] * (k - n)).astype(np.float32)
        # Write to a temporary file first so an interrupted job never leaves a broken file.
        tmp = path.with_name(f'{key}.{os.getpid()}.tmp.npz')
        np.savez_compressed(tmp, z=z0, pos=pos, n_generated=np.int64(n))
        os.replace(tmp, path)
    # Conformer diversity on heavy atoms (hydrogens mostly add noise from methyl rotations).
    heavy = pos[:n][:, z0 > 1]
    pairs = [kabsch_rmsd(heavy[i], heavy[j]) for i in range(n) for j in range(i + 1, n)]
    return key, n, float(np.mean(pairs)) if pairs else float('nan'), error


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data'), help='Output folder of prepare_data.py')
    p.add_argument('--k', type=int, default=10, help='Conformers per molecule, including the original')
    p.add_argument('--out', type=Path, help='Default: <data>/conformers_k<K>')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, help='Default: the seed in <data>/manifest.json')
    p.add_argument('--mmff-max-iters', type=int, default=500)
    p.add_argument('--limit', type=int, help='Smoke test only: first N molecules')
    args = p.parse_args()
    if args.k < 1 or args.workers < 1 or (args.limit is not None and args.limit < 1):
        p.error('k, workers and limit must be positive')
    manifest_in = args.data / 'manifest.json'
    if not manifest_in.exists():
        raise FileNotFoundError(f'{manifest_in} not found; run prepare_data.py first')
    seed = json.loads(manifest_in.read_text())['config']['seed'] if args.seed is None else args.seed
    out = args.out or args.data / f'conformers_k{args.k}'
    out.mkdir(parents=True, exist_ok=True)

    config = {'k': args.k, 'seed_new_conformers': seed + 1, 'mmff_max_iters': args.mmff_max_iters,
              'conformer_0': 'original from prepare_data.py',
              'protocol': 'atom-jepa-' + importlib.metadata.version('atom-jepa')}
    manifest_out = out / 'manifest.json'
    if manifest_out.exists() and json.loads(manifest_out.read_text())['config'] != config:
        raise ValueError(f'Settings differ from the existing files in {out}; use a new --out')
    manifest_out.write_text(json.dumps({'config': config}, indent=2))

    frames = [pd.read_csv(args.data / task / f'{split}.csv', usecols=['key', 'SMILES'])
              for task in TASKS for split in SPLITS]
    molecules = pd.concat(frames).drop_duplicates('key')  # Many molecules are in both tasks.
    if args.limit:
        molecules = molecules.head(args.limit)
    jobs = [(m.key, m.SMILES, str(args.data / 'conformers'), str(out), args.k, seed,
             args.mmff_max_iters) for m in molecules.itertuples()]
    print(f'Generating {args.k} conformers for {len(jobs)} molecules into {out}', flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(generate, jobs, chunksize=4), 1):
            results.append(result)
            if i % 100 == 0 or i == len(jobs):
                print(f'Conformers {i}/{len(jobs)}', flush=True)

    report = pd.DataFrame(results, columns=['key', 'n_generated', 'mean_pairwise_rmsd', 'error'])
    report.to_csv(out / 'report.csv', index=False)
    missing = int((report.n_generated == 0).sum())
    rmsd = report.mean_pairwise_rmsd.dropna()
    summary = {'molecules': len(report),
               'all_k_generated': int((report.n_generated == args.k).sum()),
               'fallback_to_original': int((report.n_generated == 1).sum()) if args.k > 1 else 0,
               'missing_original': missing,
               'heavy_atom_rmsd_mean': round(float(rmsd.mean()), 4) if len(rmsd) else None,
               'heavy_atom_rmsd_median': round(float(rmsd.median()), 4) if len(rmsd) else None}
    manifest_out.write_text(json.dumps({'config': config, 'summary': summary}, indent=2))
    print(json.dumps(summary, indent=2))
    if missing:
        raise SystemExit(f'{missing} molecules have no original conformer; see {out / "report.csv"}')


if __name__ == '__main__':
    main()
