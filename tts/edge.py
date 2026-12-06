import time
import asyncio
import edge_tts

from utils.logger import logger
from .base_tts import BaseTTS, State
from registry import register


@register("tts", "edgetts")
class EdgeTTS(BaseTTS):
    def txt_to_audio(self, msg: tuple[str, dict]):
        text, textevent = msg
        voice = self.opt.REF_FILE or "zh-CN-YunxiaNeural"
        voice = textevent.get('tts', {}).get('ref_file', voice)
        start = time.perf_counter()
        try:
            asyncio.run(self._collect_audio(voice, text))
            logger.info('Edge TTS took %.4fs', time.perf_counter() - start)
            if self.state == State.RUNNING and self.input_stream.tell():
                self.parent.put_audio_file(self.input_stream.getvalue(), dict(textevent, text=text))
        except Exception:
            logger.exception('Edge TTS failed')
        finally:
            self.input_stream.seek(0)
            self.input_stream.truncate()

    async def _collect_audio(self, voice, text):
        async for chunk in edge_tts.Communicate(text, voice).stream():
            if self.state != State.RUNNING:
                break
            if chunk['type'] == 'audio':
                self.input_stream.write(chunk['data'])
