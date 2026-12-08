import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from avatars.base_avatar import AudioFrameData, AvatarAssets
from test_actions import render_batches
from test_interrupt_epoch import avatar_session
from utils.logger import logger


def image(value):
    return np.full((32, 32, 3), value, dtype=np.uint8)


def render(avatar, batches):
    def steps():
        for batch in batches:
            for pair in batch:
                for frame in pair:
                    avatar.asr.output_queue.put(frame)
            avatar.asr.feat_queue.put(None)
            yield False
            avatar.process_frames(Mock(**{'is_set.side_effect': [False] * len(batch) + [True]}))

    render_batches(avatar, steps())


def pair(speaking):
    return [AudioFrameData(np.zeros(320, dtype=np.float32), type=int(not speaking)) for _ in range(2)]


class LiveVisualTest(unittest.TestCase):
    def test_home_pose_rotation_and_legacy_reset(self):
        rng = random.Random(829)
        frames = [image(i) for i in range(60)]
        with tempfile.TemporaryDirectory() as directory, patch.object(logger, 'info'):
            for batch_size in (1, 2, 4):
                for homes, duration in (([], None), ([], 0), (sorted(rng.sample(range(15), 4)), None),
                                        (sorted(rng.sample(range(15), 4)), 0)):
                    path = Path(directory) / 'home_frames.json'
                    if homes:
                        path.write_text(json.dumps(homes), encoding='utf-8')
                    else:
                        path.unlink(missing_ok=True)
                    with patch('avatars.base_avatar.Path', return_value=path):
                        options = {} if duration is None else {'transition_ms': duration}
                        avatar = avatar_session(batch_size, avatar_id='host', frames=frames, **options)
                    avatar.custom_img_cycle[1] = [image(200)]
                    avatar.custom_index[1] = 0
                    avatar.inference_batch = lambda selections, _: [
                        frame.assets.frames[frame.index] for frame in selections
                    ]
                    avatar.paste_back_frame = lambda result, _: result.copy()
                    avatar.output = Mock()
                    expected, batches = [], []
                    starts = homes or [0]
                    for i in range(12):
                        for _ in range(rng.randint(1, 3)):
                            batches.append([pair(False)] * batch_size)
                            expected += [200] * batch_size
                        start = starts[i % len(starts)]
                        for j in range(rng.randint(1, 3)):
                            batches.append([pair(True)] * batch_size)
                            expected += list(range(start + j * batch_size, start + (j + 1) * batch_size))
                    render(avatar, batches)
                    self.assertEqual([int(call.args[0][31, 0, 0]) for call in avatar.output.push_video_frame.call_args_list], expected)

    def test_transitions_use_output_frame_count_and_keep_hard_cut_at_zero(self):
        rng = random.Random(830)
        idle, talking = 20, 220
        with patch.object(logger, 'info'):
            for duration in (None, 0, 200, 21, 41, *(rng.randint(1, 280) for _ in range(10))):
                count = max(1, ((duration or 0) + 39) // 40)
                phases = [False] + [True] * (count + 1) + [False] * (count + 1)
                avatar = avatar_session(len(phases), **({} if duration is None else {'transition_ms': duration}))
                avatar.custom_img_cycle[1] = [image(idle)]
                avatar.custom_index[1] = 0
                avatar.inference_batch = lambda selections, _: [image(talking) for _ in selections]
                avatar.output = Mock()
                submitted = []
                avatar.output.push_video_frame.side_effect = lambda frame, _: submitted.append(frame.copy())
                render(avatar, [[pair(speaking) for speaking in phases]])
                expected = ([idle] + [round(idle + (talking - idle) * i / count) for i in range(1, count + 1)]
                            + [talking] + [round(talking - (talking - idle) * i / count) for i in range(1, count + 1)]
                            + [idle])
                self.assertEqual(len(submitted), len(expected))
                self.assertEqual(avatar.output.push_audio_frame.call_count, 2 * len(expected))
                legacy_idle = image(idle)
                for actual, value in zip(submitted, expected, strict=True):
                    frame = legacy_idle if not duration and value == idle else image(value)
                    cv2.putText(frame, 'LiveTalking', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .3, (128, 128, 128), 1)
                    np.testing.assert_array_equal(actual, frame)

    def test_home_frames_file_accepts_only_sorted_unique_indices(self):
        rng = random.Random(836)
        frames = [image(i) for i in range(30)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'home_frames.json'
            for _ in range(20):
                valid = sorted(rng.sample(range(len(frames)), rng.randint(2, 5)))
                path.write_text(json.dumps(valid), encoding='utf-8')
                with patch('avatars.base_avatar.Path', return_value=path):
                    avatar = avatar_session(1, avatar_id='host', frames=frames)
                self.assertEqual(avatar.home_frames, tuple(valid))
                for invalid in ([], sorted(valid, reverse=True), [len(frames)], [True], [0.0], 'nope'):
                    path.write_text(json.dumps(invalid), encoding='utf-8')
                    with self.assertRaises(ValueError), patch('avatars.base_avatar.Path', return_value=path):
                        avatar_session(1, avatar_id='host', frames=frames)

    def test_action_clip_blends_on_entry_and_exit_and_resumes_rotation(self):
        with patch.object(logger, 'info'), patch.object(logger, 'warning'):
            for duration, blending in ((0, False), (160, True)):
                frames = [image(i) for i in range(60)]
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'home_frames.json'
                    path.write_text(json.dumps([5, 15, 25]), encoding='utf-8')
                    with patch('avatars.base_avatar.Path', return_value=path):
                        avatar = avatar_session(18, avatar_id='host', frames=frames, transition_ms=duration)
                avatar.custom_img_cycle[1] = [image(20) for _ in range(18)]
                avatar.custom_index[1] = 0
                avatar.actions = {'wave': AvatarAssets([image(40 + i) for i in range(6)], frames, [(0, 0, 1, 1)] * 6)}
                avatar.inference_batch = lambda selections, _: [frame.assets.frames[frame.index] for frame in selections]
                avatar.paste_back_frame = lambda result, _: result.copy()
                avatar.output = Mock()
                submitted = []
                avatar.output.push_video_frame.side_effect = lambda frame, _: submitted.append(frame.copy())
                start = [AudioFrameData(np.zeros(320, dtype=np.float32), type=0,
                                        userdata={'status': 'start', 'action': 'wave'}),
                         AudioFrameData(np.zeros(320, dtype=np.float32), type=0)]
                render(avatar, [[pair(False), pair(False), start] + [pair(True)] * 9 + [pair(False)] * 6])
                raw = [20, 20, 40, 41, 42, 43, 44, 45, 15, 16, 17, 18, 20, 20, 20, 20, 20, 20]
                expected = [image(value) for value in raw]
                if blending:
                    for first in (2, 8, 12):
                        for step in range(1, 4):
                            expected[first + step - 1] = cv2.addWeighted(
                                image(raw[first - 1]), 1 - step / 4, image(raw[first + step - 1]), step / 4, 0)
                for frame in expected:
                    cv2.putText(frame, 'LiveTalking', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .3, (128, 128, 128), 1)
                self.assertEqual(len(submitted), len(expected))
                for actual, value in zip(submitted, expected, strict=True):
                    np.testing.assert_array_equal(actual, value)
                if not blending:
                    self.assertEqual([int(frame[31, 0, 0]) for frame in submitted[8:12]], [15, 16, 17, 18])
