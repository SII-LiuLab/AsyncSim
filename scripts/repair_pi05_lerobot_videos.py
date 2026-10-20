"""Repair short LeRobot video segments from native HDF5 without changing samples."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from fractions import Fraction
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import time

CAMERAS = {
    'observation.images.cam_high': 'cam_head',
    'observation.images.cam_left_wrist': 'cam_left_wrist',
    'observation.images.cam_right_wrist': 'cam_right_wrist',
}
VIDEO_FIELDS = ('chunk_index', 'file_index', 'from_timestamp', 'to_timestamp')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def detect_mismatches(rows, fps):
    issues = []
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid dataset FPS')
    for row in rows:
        for camera in CAMERAS:
            prefix = 'videos/'+camera+'/'
            duration = row[prefix+'to_timestamp']-row[prefix+'from_timestamp']
            encoded_frames = duration*fps
            if not math.isfinite(encoded_frames) or not math.isclose(encoded_frames, round(encoded_frames), abs_tol=1e-5):
                raise ValueError('Non-integral video segment duration')
            missing = row['length']-round(encoded_frames)
            if missing < 0:
                raise ValueError('Video segment is longer than its episode; inspect before repairing')
            if missing:
                issues.append({'episode_index': row['episode_index'], 'camera': camera,
                               'length': row['length'], 'missing_frames': missing})
    return issues


def apply_replacements(rows, replacements, fps):
    result = copy.deepcopy(rows)
    mapping = {(item['episode_index'], item['camera']): item for item in replacements}
    if len(mapping) != len(replacements):
        raise ValueError('Duplicate episode/camera replacement')
    matched = set()
    for row in result:
        for camera in CAMERAS:
            key = row['episode_index'], camera
            if key not in mapping:
                continue
            item = mapping[key]
            if item['length'] != row['length']:
                raise ValueError('Replacement changes episode length')
            prefix = 'videos/'+camera+'/'
            row[prefix+'chunk_index'] = item['chunk_index']
            row[prefix+'file_index'] = item['file_index']
            row[prefix+'from_timestamp'] = 0.0
            row[prefix+'to_timestamp'] = row['length']/fps
            matched.add(key)
    if matched != set(mapping):
        raise ValueError('Replacement refers to an unknown episode/camera')
    return result


def metadata(source):
    import pyarrow.parquet as pq
    tables = {p.relative_to(source): pq.read_table(p)
              for p in sorted((source/'meta/episodes').rglob('*.parquet'))}
    rows = [row for table in tables.values() for row in table.to_pylist()]
    if len({row['episode_index'] for row in rows}) != len(rows):
        raise ValueError('Duplicate episode indices')
    return tables, rows


def make_plan(source, raw, output):
    import h5py
    info = json.loads((source/'meta/info.json').read_text())
    if info['codebase_version'] != 'v3.0' or info['fps'] != 25:
        raise ValueError('This repair requires the inspected 25-FPS LeRobot v3 export')
    tables, rows = metadata(source)
    if len(rows) != info['total_episodes'] or sum(row['length'] for row in rows) != info['total_frames']:
        raise ValueError('Dataset totals disagree with episode metadata')
    by_prompt = defaultdict(list)
    for row in rows:
        if len(row['tasks']) != 1:
            raise ValueError('Expected one task prompt per episode')
        by_prompt[row['tasks'][0]].append(row)
    native = {}
    for task in sorted(raw.iterdir()):
        files = sorted((task/'arx_x5/data').glob('episode_*.hdf5'),
                       key=lambda path: int(path.stem.removeprefix('episode_')))
        if not files:
            continue
        with h5py.File(files[0], 'r') as handle:
            prompt = handle['instruction'][()]
            if isinstance(prompt, bytes):
                prompt = prompt.decode()
        episodes = sorted(by_prompt.pop(str(prompt)), key=lambda row: row['episode_index'])
        if len(files) != len(episodes):
            raise ValueError('Native and LeRobot task episode counts differ')
        for row, path in zip(episodes, files, strict=True):
            native[row['episode_index']] = str(path)
    if by_prompt or len(native) != len(rows):
        raise ValueError('Unmapped native episodes')
    issues = detect_mismatches(rows, info['fps'])
    chunks = {camera: 1+max(row['videos/'+camera+'/chunk_index'] for row in rows)
              for camera in CAMERAS}
    counts = defaultdict(int)
    for item in issues:
        camera = item['camera']
        item.update(native_hdf5=native[item['episode_index']], chunk_index=chunks[camera],
                    file_index=counts[camera])
        counts[camera] += 1
        item['video_path'] = info['video_path'].format(video_key=camera,
            chunk_index=item['chunk_index'], file_index=item['file_index'])
        with h5py.File(item['native_hdf5'], 'r') as handle:
            colors = handle['vision/'+CAMERAS[camera]+'/colors']
            if len(colors) != item['length']:
                raise ValueError('Original camera frames do not match numeric rows: '+str(item))
    return {'source': str(source), 'raw': str(raw), 'output': str(output),
            'fps': info['fps'], 'episodes': len(rows), 'total_frames': info['total_frames'],
            'source_meta_hashes': {str(p): file_hash(source/p) for p in tables},
            'source_info_sha256': file_hash(source/'meta/info.json'),
            'repair_code_sha256': file_hash(__file__), 'repairs': issues}


def create_overlay(source, output, plan):
    output.mkdir(parents=True, exist_ok=True)
    marker = output/'.repair/plan.json'
    if marker.exists():
        if json.loads(marker.read_text()) != plan:
            raise ValueError('Existing output belongs to a different repair plan')
        return
    if any(output.iterdir()):
        raise ValueError('Refusing to modify a nonempty unowned dataset directory')
    write_json(marker, plan)
    (output/'data').symlink_to(source/'data', target_is_directory=True)
    (output/'meta').mkdir()
    for path in (source/'meta').iterdir():
        if path.name != 'episodes':
            (output/'meta'/path.name).symlink_to(path, target_is_directory=path.is_dir())
    for camera in CAMERAS:
        target = output/'videos'/camera
        target.mkdir(parents=True)
        for path in (source/'videos'/camera).iterdir():
            (target/path.name).symlink_to(path, target_is_directory=path.is_dir())


def repair_video(item, output, fps, threads):
    import av
    import h5py
    import numpy as np
    from XPolicyLab.utils.process_data import decode_image_bit
    target = Path(output)/item['video_path']
    report_path = Path(output)/'.repair/videos'/(
        str(item['episode_index'])+'_'+CAMERAS[item['camera']]+'.json')
    if report_path.exists():
        prior = json.loads(report_path.read_text())
        if prior['input'] != item or not target.exists() or file_hash(target) != prior['sha256']:
            raise ValueError('Existing repair evidence disagrees with its file')
        return prior
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.mp4.tmp')
    samples = {0, item['length']//2, item['length']-1}
    reference = {}
    raw_hash = hashlib.sha256()
    start = time.monotonic()
    with h5py.File(item['native_hdf5'], 'r') as handle, av.open(str(temporary), 'w', format='mp4') as video:
        stream = video.add_stream('libsvtav1', rate=fps)
        stream.width, stream.height = 640, 480
        stream.pix_fmt = 'yuv420p'
        stream.time_base = Fraction(1, fps)
        stream.options = {'preset': '12', 'crf': '18', 'svtav1-params': 'lp='+str(threads)}
        colors = handle['vision/'+CAMERAS[item['camera']]+'/colors']
        for index in range(item['length']):
            encoded = colors[index]
            body = bytes(encoded)
            raw_hash.update(len(body).to_bytes(8, 'little'))
            raw_hash.update(body)
            image = np.asarray(decode_image_bit(encoded))
            if image.shape != (480, 640, 3) or image.dtype != np.uint8:
                raise ValueError('Unexpected native RGB image format')
            if index in samples:
                reference[index] = image
            frame = av.VideoFrame.from_ndarray(image, format='rgb24')
            frame.pts, frame.time_base = index, Fraction(1, fps)
            for packet in stream.encode(frame):
                video.mux(packet)
        # Draining the encoder is required to retain delayed terminal frames.
        for packet in stream.encode():
            video.mux(packet)
    errors = {}
    count = 0
    with av.open(str(temporary)) as video:
        stream = video.streams.video[0]
        if stream.frames != item['length'] or stream.average_rate != fps:
            raise ValueError('Encoded video frame count/FPS mismatch')
        for index, frame in enumerate(video.decode(stream)):
            if not math.isclose(frame.time, index/fps, abs_tol=1e-6):
                raise ValueError('Encoded PTS is not aligned with the numeric frame index')
            if index in samples:
                rgb = frame.to_ndarray(format='rgb24')
                error = float(np.mean(np.abs(rgb.astype(np.float32)-reference[index])))
                if error > 8:
                    raise ValueError('Re-encoded RGB frame differs excessively from its original')
                errors[str(index)] = error
            count += 1
    if count != item['length'] or len(errors) != len(samples):
        raise ValueError('Incomplete encoded video validation')
    temporary.replace(target)
    report = {'input': item, 'frames': count, 'fps': fps, 'codec': 'av1',
              'pixel_format': 'yuv420p', 'original_rgb_mean_absolute_errors': errors,
              'source_encoded_frames_sha256': raw_hash.hexdigest(),
              'sha256': file_hash(target), 'seconds': time.monotonic()-start}
    write_json(report_path, report)
    return report


def publish_metadata(source, output, plan):
    import pyarrow as pa
    import pyarrow.parquet as pq
    tables, rows = metadata(source)
    fixed = apply_replacements(rows, plan['repairs'], plan['fps'])
    if detect_mismatches(fixed, plan['fps']):
        raise ValueError('Remaining frame-count mismatches after repair')
    offset = 0
    for relative, table in tables.items():
        new_rows = fixed[offset:offset+len(table)]
        replacement = pa.Table.from_pylist(new_rows, schema=table.schema)
        unchanged = [name for name in table.column_names if not name.startswith('videos/')]
        if not table.select(unchanged).equals(replacement.select(unchanged)):
            raise ValueError('Repair changed non-video metadata')
        target = output/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.parquet.tmp')
        pq.write_table(replacement, temporary, compression='snappy')
        temporary.replace(target)
        offset += len(table)
    _, readback = metadata(output)
    if detect_mismatches(readback, plan['fps']) or len(readback) != plan['episodes']:
        raise ValueError('Published metadata did not pass read-back validation')
    return readback


def validate_native_reader(output, plan, rows):
    cache = output/'.repair/hf_cache'
    cache.mkdir(exist_ok=True)
    os.environ['HF_DATASETS_CACHE'] = str(cache)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset(repo_id='RoboDojo_sim_arx-x5_v30', root=output, video_backend='pyav')
    episodes = {item['episode_index'] for item in plan['repairs']}
    indices = sorted({index for row in rows if row['episode_index'] in episodes
                      for index in [row['dataset_from_index'], row['dataset_to_index']-1]})
    checked = []
    for index in indices:
        sample = dataset[index]
        if not all(sample[camera].shape == (3, 480, 640) for camera in CAMERAS):
            raise ValueError('Native reader returned an unexpected image shape')
        checked.append(index)
    return {'passed': True, 'boundary_samples_read': len(checked), 'indices': checked,
            'original_failing_sample_read': 310404 in checked, 'tolerance_s': dataset.tolerance_s}


def main(args):
    source, raw, output = args.source.resolve(), args.raw.resolve(), args.output.absolute()
    if output == source or output.is_relative_to(source):
        raise ValueError('Repair output must not modify the source dataset')
    plan = make_plan(source, raw, output)
    create_overlay(source, output, plan)
    progress = {'phase': 'encoding', 'total': len(plan['repairs']), 'completed': 0,
                'started_at': time.time(), 'output': str(output)}
    write_json(output/'.repair/progress.json', progress)
    print(json.dumps(progress), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(repair_video, item, str(output), plan['fps'], args.threads)
                   for item in plan['repairs']]
        for future in as_completed(futures):
            report = future.result()
            progress.update(completed=progress['completed']+1, updated_at=time.time())
            write_json(output/'.repair/progress.json', progress)
            print(json.dumps({'completed': progress['completed'], 'total': progress['total'],
                'episode': report['input']['episode_index'], 'camera': report['input']['camera'],
                'frames': report['frames'], 'seconds': report['seconds']}), flush=True)
    progress.update(phase='validating_native_reader', updated_at=time.time())
    write_json(output/'.repair/progress.json', progress)
    rows = publish_metadata(source, output, plan)
    native = validate_native_reader(output, plan, rows)
    result = {'passed': True, 'source': str(source), 'output': str(output),
              'episodes': plan['episodes'], 'total_frames': plan['total_frames'],
              'repaired_camera_segments': len(plan['repairs']),
              'repaired_episodes': len({item['episode_index'] for item in plan['repairs']}),
              'fps': plan['fps'], 'numeric_data_reused_unchanged': (output/'data').resolve()==source/'data',
              'source_info_sha256': plan['source_info_sha256'], 'native_reader': native,
              'repair_code_sha256': plan['repair_code_sha256'], 'finished_at': time.time()}
    if not result['numeric_data_reused_unchanged']:
        raise ValueError('Numeric training data was unexpectedly replaced')
    write_json(output/'.repair/ready.json', result)
    progress.update(phase='ready', updated_at=time.time())
    write_json(output/'.repair/progress.json', progress)
    print(json.dumps(result), flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=2)
    arguments = parser.parse_args()
    try:
        main(arguments)
    except Exception as error:
        write_json(arguments.output/'.repair/failure.json', {
            'type': type(error).__name__, 'error': str(error), 'failed_at': time.time()})
        raise
