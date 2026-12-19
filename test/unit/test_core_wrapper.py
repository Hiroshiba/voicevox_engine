"""CoreWrapper のテスト"""

from unittest.mock import Mock

import numpy as np
import pytest

from voicevox_engine.core.core_wrapper import (
    CoreError,
    CoreWrapper,
    OldCoreError,
    _check_and_type_apis,
)


def test_rejects_incompatible_singing_apis() -> None:
    """テンション対応前の試用コアで呼び出せない歌唱関数を拒否する。"""
    core = CoreWrapper.__new__(CoreWrapper)
    core.core = Mock(
        spec=[
            "predict_sing_f0_forward",
            "predict_sing_f0_forward_v2",
            "predict_sing_volume_forward",
            "predict_sing_volume_forward_v2",
            "sf_decode_forward_v2",
        ]
    )
    core.api_exists = _check_and_type_apis(core.core)
    frames_int = np.zeros((1, 1), dtype=np.int64)
    frames_float = np.zeros((1, 1), dtype=np.float32)
    style_id = np.array([6000], dtype=np.int64)

    with pytest.raises(CoreError):
        core.predict_sing_f0_forward(1, frames_int, frames_int, style_id)
    with pytest.raises(CoreError):
        core.predict_sing_volume_forward(
            1, frames_int, frames_int, frames_float, style_id
        )
    with pytest.raises(OldCoreError):
        core.predict_sing_f0_forward_v2(
            1, frames_int, frames_int, frames_float, style_id
        )
    with pytest.raises(OldCoreError):
        core.predict_sing_volume_forward_v2(
            1,
            frames_int,
            frames_int,
            frames_float,
            frames_float,
            frames_float,
            style_id,
        )
    with pytest.raises(OldCoreError):
        core.sf_decode_forward_v2(
            1, frames_int, frames_float, frames_float, frames_float, style_id
        )
