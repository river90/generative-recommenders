#!/usr/bin/env python3
"""Generate a small synthetic game behavior log for pipeline smoke tests only."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--num-users", type=int, default=100)
    p.add_argument("--num-games", type=int, default=60)
    p.add_argument("--days", type=int, default=75)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    users = [f"u_{i:05d}" for i in range(args.num_users)]
    games = [f"game_{i:04d}" for i in range(args.num_games)]
    topics = 6
    user_vec = rng.dirichlet(np.ones(topics), size=args.num_users)
    game_vec = rng.dirichlet(np.ones(topics) * 0.4, size=args.num_games)
    affinity = user_vec @ game_vec.T
    start = int(pd.Timestamp("2026-01-01", tz="UTC").timestamp())
    rows = []
    for u, user in enumerate(users):
        installed = set()
        for day in rng.choice(args.days, size=args.days // 2, replace=False):
            probs = np.exp(affinity[u] * 8)
            probs /= probs.sum()
            for g in rng.choice(args.num_games, size=5, replace=False, p=probs):
                ts = start + int(day) * 86400 + int(rng.integers(0, 86400))
                rows.append((user, games[g], "exposure", ts))
                if rng.random() > 0.65:
                    continue
                ts += int(rng.integers(10, 600))
                rows.append((user, games[g], "launch", ts))
                if g not in installed and rng.random() < 0.35:
                    ts += int(rng.integers(30, 1800))
                    rows.append((user, games[g], "download", ts))
                    installed.add(g)
                if g in installed and rng.random() < 0.25:
                    rows.append((user, games[g], "pay", ts + int(rng.integers(3600, 86400))))
    df = pd.DataFrame(rows, columns=["user_id", "app_id", "event_type", "ts"])
    df = df[df.ts < start + args.days * 86400].sort_values(["user_id", "ts"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"{output}: {len(df)} rows, {df.user_id.nunique()} users, {df.app_id.nunique()} games")


if __name__ == "__main__":
    main()
