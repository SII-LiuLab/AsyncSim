#!/usr/bin/env python3
"""Partition whole tasks without changing frozen layout identities or task targets."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

from run_pi05_parallel_eval import digest, step_limit, write_json


def shard_plan(plan: dict, count: int, limits: dict[str, int]) -> list[dict]:
    tasks = plan['tasks']
    if plan['task_count'] != len(tasks) or len({t['name'] for t in tasks}) != len(tasks):
        raise ValueError('Source plan must have unique tasks and a consistent task_count')
    if type(count) is not int or not 1 <= count <= len(tasks):
        raise ValueError('Shard count must be positive and cannot exceed the task count')
    for task in tasks:
        episodes = task['episodes']
        if (len({e['trial'] for e in episodes}) != len(episodes)
                or len({(e['eval_seed'], e['layout_id']) for e in episodes}) != len(episodes)):
            raise ValueError('A layout or trial is repeated within a task')
        if limits[task['name']] <= 0:
            raise ValueError('Official task limits must be positive')
    groups = [[] for _ in range(count)]
    loads = [0] * count
    for task in sorted(tasks, key=lambda t: (-limits[t['name']] * min(
            int(t.get('target_episodes', 100)), len(t['episodes'])), t['name'])):
        index = min(range(count), key=lambda i: (loads[i], i))
        groups[index].append(deepcopy(task))
        loads[index] += limits[task['name']] * min(int(task.get('target_episodes', 100)), len(task['episodes']))
    shards = []
    for index, group in enumerate(groups):
        row = deepcopy(plan)
        row.update(tasks=sorted(group, key=lambda t: t['name']), task_count=len(group),
            shard=index, shard_count=count, sharding='whole_task_official_step_budget',
            candidate_total=sum(len(t['episodes']) for t in group),
            available_valid_target_upper_bound=sum(min(int(t.get('target_episodes', 100)),
                len(t['episodes'])) for t in group),
            requested_total=sum(int(t.get('target_episodes', 100)) for t in group),
            estimated_control_steps=loads[index])
        if 'available_total' in row:
            row['available_total'] = row['available_valid_target_upper_bound']
        if 'pending_layouts' in row:
            names = {t['name'] for t in group}
            row['pending_layouts'] = [r for r in row['pending_layouts'] if r['task'] in names]
        shards.append(row)
    return shards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--shards', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    shards = shard_plan(plan, args.shards, {t['name']: step_limit(t['name']) for t in plan['tasks']})
    for row in shards:
        row['parent_plan_sha256'] = digest(args.plan)
        write_json(args.output / f"async-single-{row['shard']}-plan.json", row)


if __name__ == '__main__':
    main()
