import copy
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1]/'scripts/repair_pi05_lerobot_videos.py'
SPEC = importlib.util.spec_from_file_location('pi05_video_repair', PATH)
repair = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(repair)


class Pi05VideoRepairTests(unittest.TestCase):
    def row(self, episode=556, length=661):
        row = {'episode_index': episode, 'length': length, 'dataset_from_index': 309744,
               'dataset_to_index': 310405, 'stats': {'action': [1.0, 2.0]}}
        for camera in repair.CAMERAS:
            prefix = 'videos/'+camera+'/'
            row.update({prefix+'chunk_index': 0, prefix+'file_index': 42,
                        prefix+'from_timestamp': 184.16,
                        prefix+'to_timestamp': 184.16+length/25})
        return row

    def test_detects_missing_terminal_frame(self):
        row = self.row()
        row['videos/observation.images.cam_high/to_timestamp'] = 210.56
        issues = repair.detect_mismatches([row], 25)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]['missing_frames'], 1)
        self.assertEqual(issues[0]['camera'], 'observation.images.cam_high')

    def test_replacement_preserves_all_other_values_and_source(self):
        original = [self.row(), self.row(557)]
        before = copy.deepcopy(original)
        item = {'episode_index': 556, 'camera': 'observation.images.cam_high',
                'length': 661, 'chunk_index': 1, 'file_index': 0}
        fixed = repair.apply_replacements(original, [item], 25)
        self.assertEqual(original, before)
        self.assertEqual(fixed[1], original[1])
        self.assertEqual(fixed[0]['stats'], original[0]['stats'])
        self.assertEqual(fixed[0]['dataset_to_index'], 310405)
        self.assertEqual(fixed[0]['videos/observation.images.cam_high/from_timestamp'], 0)
        self.assertEqual(fixed[0]['videos/observation.images.cam_high/to_timestamp'], 26.44)
        self.assertEqual(repair.detect_mismatches(fixed, 25), [])

    def test_rejects_duplicate_replacement(self):
        item = {'episode_index': 556, 'camera': 'observation.images.cam_high',
                'length': 661, 'chunk_index': 1, 'file_index': 0}
        with self.assertRaises(ValueError):
            repair.apply_replacements([self.row()], [item, item], 25)

    def test_rejects_changed_episode_length(self):
        item = {'episode_index': 556, 'camera': 'observation.images.cam_high',
                'length': 660, 'chunk_index': 1, 'file_index': 0}
        with self.assertRaises(ValueError):
            repair.apply_replacements([self.row()], [item], 25)

    def test_rejects_nonintegral_frame_duration(self):
        row = self.row()
        row['videos/observation.images.cam_high/to_timestamp'] += 0.01
        with self.assertRaises(ValueError):
            repair.detect_mismatches([row], 25)


if __name__=='__main__':
    unittest.main()
