"""FrameAudioQuery のテスト"""

import pytest
from pydantic import ValidationError

from voicevox_engine.tts_pipeline.model import FrameAudioQuery, FramePhoneme


@pytest.mark.parametrize("tension", [[0.0], [0.0, 0.0, 0.0]])
def test_validate_tension(tension: list[float]) -> None:
    """テンションの長さが音素の合計フレーム数と異なる場合にエラーとなる。"""
    with pytest.raises(ValidationError, match="テンションの数"):
        FrameAudioQuery(
            f0=[440.0, 440.0],
            volume=[1.0, 1.0],
            phonemes=[FramePhoneme(phoneme="a", frame_length=2)],
            tension=tension,
            volumeScale=1.0,
            outputSamplingRate=48000,
            outputStereo=False,
        )
