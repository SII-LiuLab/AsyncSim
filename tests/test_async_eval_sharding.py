from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from shard_async_eval_plan import shard_plan


class AsyncShardingTests(unittest.TestCase):
    def plan(self):
        return {'task_count': 54, 'candidate_total': 54 * 150, 'requested_total': 5400,
            'available_total': 5400, 'pending_layouts': [], 'tasks': [
                {'name': f'task{i:02d}', 'target_episodes': 100, 'episodes': [
                    {'trial': j, 'eval_seed': j // 50, 'layout_id': j % 50,
                     'layout_sha256': str(j), 'repeat': 0} for j in range(150)]} for i in range(54)]}

    def test_eight_shards_cover_all_tasks_once_and_preserve_each_candidate(self):
        plan = self.plan()
        original = deepcopy(plan)
        shards = shard_plan(plan, 8, {t['name']: 500 for t in plan['tasks']})
        tasks = [t for s in shards for t in s['tasks']]
        self.assertEqual(len(shards), 8)
        self.assertEqual(sorted(tasks, key=lambda t: t['name']), plan['tasks'])
        self.assertEqual(plan, original)
        self.assertEqual(sum(s['candidate_total'] for s in shards), 8100)
        self.assertEqual(sum(s['available_total'] for s in shards), 5400)
        self.assertEqual(sum(s['requested_total'] for s in shards), 5400)
        self.assertEqual(sorted(s['task_count'] for s in shards), [6, 6, 7, 7, 7, 7, 7, 7])
        shards[0]['tasks'][0]['episodes'][0]['trial'] = -1
        self.assertEqual(plan, original)

    def test_repeated_layouts_or_bad_denominators_are_rejected(self):
        for bad in ('layout', 'trial', 'task_count', 'task_name', 'shard_count'):
            plan = self.plan()
            count = 8
            if bad == 'layout':
                plan['tasks'][0]['episodes'][1].update(eval_seed=0, layout_id=0)
            elif bad == 'trial':
                plan['tasks'][0]['episodes'][1]['trial'] = 0
            elif bad == 'task_count':
                plan['task_count'] = 0
            elif bad == 'task_name':
                plan['tasks'][1]['name'] = plan['tasks'][0]['name']
            else:
                count = 55
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                shard_plan(plan, count, {t['name']: 500 for t in plan['tasks']})


if __name__ == '__main__':
    unittest.main()
