import numpy as np

from avlingua.data import (
    AVExample,
    read_manifest,
    synth_audio,
    synth_sample,
    synth_video,
)


def test_synth_audio_shape_and_determinism():
    a = synth_audio(seconds=1.0, sample_rate=8000.0, seed=0)
    b = synth_audio(seconds=1.0, sample_rate=8000.0, seed=0)
    assert a.shape == (8000,)
    assert np.array_equal(a, b)


def test_synth_video_has_motion():
    frames = synth_video(num_frames=8, seed=1)
    assert frames.shape == (8, 32, 32)
    # 帧间存在差异（有运动）。
    assert np.abs(np.diff(frames, axis=0)).sum() > 0


def test_synth_sample_has_both_modalities():
    sample = synth_sample(seed=5)
    assert sample.audio is not None
    assert sample.video is not None


def test_read_manifest(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text(
        '{"uid": "1", "instruction": "描述", "reference": "一段视频"}\n'
        "\n"
        '{"uid": "2", "instruction": "有声音吗", "video_path": "v.mp4"}\n',
        encoding="utf-8",
    )
    items = list(read_manifest(path))
    assert len(items) == 2
    assert isinstance(items[0], AVExample)
    assert items[0].reference == "一段视频"
    assert items[1].video_path == "v.mp4"
