"""Audio/video pairing invariants: an open sentence keeps the talking base and its own audio."""

import json
import random
import tempfile
import time
import unittest
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from avatars.audio_features.base_asr import BaseASR
from avatars.audio_features.whisper import WhisperASR
from avatars.base_avatar import AudioFrameData
from test_actions import render_batches
from test_interrupt_epoch import avatar_session
from utils.logger import logger

FPS = 25


def asr(l=10, r=10, batch_size=2):
    opt = SimpleNamespace(fps=FPS, batch_size=batch_size, l=l, r=r)
    return BaseASR(opt, SimpleNamespace(custom_audiotype=0, epoch=0))


def frame(marker, type=0, **userdata):
    return AudioFrameData(np.full(320, marker, dtype=np.float32), type=type, userdata=userdata)


class SentenceStarvationTest(unittest.TestCase):
    def test_open_sentence_waits_for_audio_in_flight(self):
        """A frame that arrives after the renderer asks for it is still the frame it gets."""
        audio = asr()
        sentence = object()
        audio.put_audio_frame(frame(1.0).data, {'_sentence': sentence})
        self.assertEqual(audio.get_audio_frame().data[0], 1.0)

        late = frame(2.0)
        timer = Thread(target=lambda: (time.sleep(0.03), audio.put_audio_frame(late.data, {'_sentence': sentence})))
        timer.start()
        got = audio.get_audio_frame()
        timer.join()
        self.assertEqual(got.type, 0)
        self.assertEqual(got.data[0], 2.0)

    def test_stalled_sentence_falls_back_to_silence_and_closes(self):
        """A sender that dies mid-sentence must not freeze the renderer."""
        audio = asr()
        audio.SENTENCE_STALL_TIMEOUT = 0.02
        audio.put_audio_frame(frame(1.0).data, {'_sentence': object()})
        audio.get_audio_frame()
        self.assertEqual(audio.get_audio_frame().type, 1)
        self.assertFalse(audio.sentence_open)

    def test_flush_talk_closes_the_sentence(self):
        audio = asr()
        audio.put_audio_frame(frame(1.0).data, {'_sentence': object()})
        audio.flush_talk()
        self.assertFalse(audio.sentence_open)


def pixels(value, idle=False):
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:, :, 0] = value
    image[:, :, 1] = 255 if idle else 0
    return image


def pair(marker, type=0, **userdata):
    return [frame(marker, type=type, **userdata)] * 2


def kind(image):
    """0 = idle clip, 1 = talking base, 2 = crossfade of the two."""
    if image[0, 0, 1] == 255:
        return 0
    return 1 if image[0, 0, 1] == 0 else 2


def render(avatar, batches):
    """Drive inference and process_frames over a scripted list of batches."""
    def steps():
        for batch in batches:
            for audio_pair in batch:
                for audio_frame in audio_pair:
                    avatar.asr.output_queue.put(audio_frame)
            avatar.asr.feat_queue.put(None)
            yield False
            avatar.process_frames(Mock(**{'is_set.side_effect': [False] * len(batch) + [True]}))
    render_batches(avatar, steps())


class SentenceFrameSourceTest(unittest.TestCase):
    def test_silent_pair_inside_a_sentence_keeps_the_talking_base(self):
        """No idle clip and no second crossfade between a sentence's start and its end."""
        rng = random.Random(1120)
        transition = 200 * FPS // 1000
        with tempfile.TemporaryDirectory() as directory, patch.object(logger, 'info'):
            for batch_size in (1, 2, 3):
                for _ in range(6):
                    homes = sorted(rng.sample(range(5, 40), 3))
                    path = Path(directory) / 'home_frames.json'
                    path.write_text(json.dumps(homes), encoding='utf-8')
                    with patch('avatars.base_avatar.Path', return_value=path):
                        avatar = avatar_session(batch_size, avatar_id='host',
                                                frames=[pixels(100 + i) for i in range(60)], transition_ms=200)
                    avatar.custom_img_cycle[1] = [pixels(0, idle=True)]
                    avatar.custom_index[1] = 0
                    avatar.inference_batch = lambda selections, _: [frame.assets.frames[frame.index]
                                                                    for frame in selections]
                    avatar.paste_back_frame = lambda result, _: result.copy()
                    avatar.output = Mock()

                    script, sentences = [], []
                    for _ in range(3):
                        sentence, start = object(), len(script)
                        count = rng.randint(2 * transition, 3 * transition)
                        silent = set(rng.sample(range(1, count - 1), rng.randint(0, (count - 2) // 2)))
                        for i in range(count):
                            status = 'start' if i == 0 else ('end' if i == count - 1 else None)
                            script.append((pair(100 + i, type=int(i in silent),
                                                _sentence=sentence, **({'status': status} if status else {})), True))
                        sentences.append((start, len(script)))
                        for _ in range(batch_size):
                            script.append((pair(0, type=1), False))
                    batches = [[audio_pair for audio_pair, _ in script[i:i + batch_size]]
                               for i in range(0, len(script), batch_size)]
                    batches[-1] += [pair(0, type=1) for _ in range(batch_size - len(batches[-1]))]
                    render(avatar, batches)

                    images = [call.args[0] for call in avatar.output.push_video_frame.call_args_list]
                    kinds = [kind(image) for image in images]
                    indices = [int(image[0, 0, 0]) - 100 for image in images]
                    starts = []
                    for number, (start, end) in enumerate(sentences):
                        # The entry crossfade may blend, the rest of the sentence may not.
                        self.assertLessEqual(kinds[start:end].count(2), transition - 1)
                        steady = start + transition - 1
                        if steady < end:
                            self.assertEqual(kinds[steady:end], [1] * (end - steady),
                                             f'batch {batch_size} sentence {number}')
                            self.assertEqual(indices[steady:end],
                                             list(range(indices[steady], indices[steady] + end - steady)),
                                             f'batch {batch_size} sentence {number}')
                            starts.append(indices[steady] - (transition - 1))
                    self.assertEqual(starts, homes)


class WhisperWindowTest(unittest.TestCase):
    def test_feature_window_is_centred_on_the_paired_audio(self):
        """The whisper window of a video frame must cover the audio paired with that frame."""
        rng = random.Random(7331)
        cases = [(10, 10, 1), (10, 10, 8), (20, 10, 3), (10, 20, 4), (0, 0, 2)]
        cases += [(rng.randint(0, 20), rng.randint(0, 20), rng.randint(1, 8)) for _ in range(8)]
        for l, r, batch_size in cases:
            with self.subTest(l=l, r=r, batch_size=batch_size):
                opt = SimpleNamespace(fps=FPS, batch_size=batch_size, l=l, r=r)
                whisper = WhisperASR(opt, SimpleNamespace(custom_audiotype=0, epoch=0),
                                     SimpleNamespace(audio2feat=lambda wav: features_of(wav, whisper_chunk(opt))))
                for marker in range(l + r + 2 * batch_size):
                    whisper.put_audio_frame(np.full(whisper.chunk, marker, dtype=np.float32), {})
                whisper.warm_up()
                whisper.run_step()
                chunks = [whisper.output_queue.get() for _ in range(batch_size * 2)]
                for index, window in enumerate(whisper.feat_queue.get()):
                    length = l + r + 2 * batch_size
                    center = int((index + l / 2) * 2)
                    if center - 4 < 0 or center + 6 > length:
                        continue  # the window is clamped at the buffer edge, not a pairing question
                    paired = np.mean([chunk.data[0] for chunk in chunks[2 * index:2 * index + 2]])
                    self.assertAlmostEqual(float(np.mean(window)), paired, delta=0.5,
                                           msg=f'l={l} r={r} batch={batch_size} frame={index}')


def whisper_chunk(opt):
    return 16000 // (opt.fps * 2)


def features_of(wav, chunk):
    """One feature per 20 ms chunk, tagged with the marker of the chunk it covers."""
    rows = wav[:len(wav) // chunk * chunk].reshape(-1, chunk)[:, 0]
    return np.repeat(rows[:, None], 384, axis=1)


if __name__ == '__main__':
    unittest.main()
