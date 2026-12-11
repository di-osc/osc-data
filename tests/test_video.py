"""Tests for the Video class."""

from pathlib import Path
import tempfile

import av
import numpy as np
import pytest

from osc_data.video import Video
from osc_data.audio import Audio

ASSETS_DIR = Path(__file__).parent.parent / "osc_data" / "assets" / "video"
AUDIO_ASSETS_DIR = Path(__file__).parent.parent / "osc_data" / "assets" / "audio"


class TestVideoLoad:
    """Tests for video loading functionality."""

    def test_load_local_video(self):
        """Test loading local video file."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=video_path).load()

        assert video.uri == video_path
        assert type(video.data) is np.ndarray
        assert video.fps is not None
        assert video.duration is not None
        assert video.data.shape[0] > 0  # At least one frame
        assert len(video.data.shape) == 4  # (N, H, W, C)

    def test_load_without_uri_raises(self):
        """Test that loading without URI raises ValueError."""
        video = Video()
        with pytest.raises(ValueError, match="URI is not set"):
            video.load()

    def test_load_example(self):
        """Test loading the example video."""
        video = Video().load_example()

        assert video.data is not None
        assert video.width == 128
        assert video.height == 128
        assert video.fps == 30
        assert video.duration == 2.0
        assert video.data.shape[0] == 60  # 2 seconds * 30 fps

    def test_key_frames_loaded(self):
        """Test that key frames are loaded."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        assert video.key_frames is not None
        assert isinstance(video.key_frames, list)


class TestVideoSave:
    """Tests for video saving functionality."""

    def test_save_mp4(self):
        """Test saving video as MP4."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "test_output.mp4"
            video.save(str(tmp_path))
            assert tmp_path.exists()

            # Load saved video and verify
            saved_video = Video(uri=str(tmp_path)).load()
            assert saved_video.fps == video.fps
            assert saved_video.width == video.width
            assert saved_video.height == video.height

    def test_save_overwrites_existing_file(self):
        """目标路径已存在时覆盖写入，不报错。"""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "out.mp4"
            out.write_bytes(b"placeholder")
            video.save(str(out))
            saved = Video(uri=str(out)).load()
            assert saved.fps == video.fps
            assert saved.width == video.width

    def test_save_without_data_raises(self):
        """Test that saving without data raises ValueError."""
        video = Video()
        with pytest.raises(ValueError, match="data is not set"):
            video.save("/tmp/test.mp4")


class TestVideoAudio:
    """Tests for video audio operations."""

    def test_extract_audio_no_audio_raises(self):
        """Test that extracting audio from video without audio raises error."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        # The example video has no audio, so this should raise
        with pytest.raises((ValueError, RuntimeError), match="no audio track"):
            video.extract_audio()

    def test_remove_audio(self):
        """Test removing audio from video."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "no_audio.mp4"
            no_audio_video = video.remove_audio(str(output_path))

            assert output_path.exists()
            assert no_audio_video.has_audio is False

    def test_combine_video_audio(self):
        """Test combining video and audio."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        # Create a simple test audio with mono format (simpler for AAC)
        audio = Audio()
        # Generate audio at 22050 Hz matching video duration
        audio.sample_rate = 22050
        duration_samples = int(audio.sample_rate * video.duration)
        # Create mono audio (1D array)
        audio.data = np.random.randn(duration_samples).astype(np.float32) * 0.1

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "combined.mp4"
            combined = Video.combine_video_audio(video, audio, str(output_path))

            assert output_path.exists()
            assert combined.has_audio is True
            assert combined.fps == video.fps

    def test_combine_video_audio_without_data_raises(self):
        """Test that combining without video data raises ValueError."""
        video = Video()
        audio = Audio()
        audio.data = np.array([0.1, 0.2, 0.3])
        audio.sample_rate = 22050

        with pytest.raises(ValueError, match="Video data is not set"):
            Video.combine_video_audio(video, audio, "/tmp/test.mp4")

    def test_combine_video_audio_without_audio_data_raises(self):
        """Test that combining without audio data raises ValueError."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()
        audio = Audio()

        with pytest.raises(ValueError, match="Audio data is not set"):
            Video.combine_video_audio(video, audio, "/tmp/test.mp4")


class TestVideoCrop:
    """Tests for video crop operations."""

    def test_crop_center(self):
        """Test cropping center region of video."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        # Crop 64x64 from center (original is 128x128)
        x = (video.width - 64) // 2
        y = (video.height - 64) // 2
        cropped = video.crop(x, y, 64, 64)

        assert cropped.width == 64
        assert cropped.height == 64
        assert cropped.data.shape == (video.data.shape[0], 64, 64, 3)
        assert cropped.fps == video.fps

    def test_crop_top_left(self):
        """Test cropping top-left corner."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        cropped = video.crop(0, 0, 50, 50)

        assert cropped.width == 50
        assert cropped.height == 50

    def test_crop_out_of_bounds_raises(self):
        """Test that cropping out of bounds raises ValueError."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        with pytest.raises(ValueError, match="exceeds video bounds"):
            video.crop(100, 100, 50, 50)  # Would exceed 128x128 bounds

    def test_crop_without_data_raises(self):
        """Test that cropping without data raises ValueError."""
        video = Video()
        with pytest.raises(ValueError, match="data is not set"):
            video.crop(0, 0, 50, 50)


class TestVideoResize:
    """Tests for video resize operations."""

    def test_resize_smaller(self):
        """Test resizing video to smaller dimensions."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        resized = video.resize(64, 64)

        assert resized.width == 64
        assert resized.height == 64
        assert resized.data.shape == (video.data.shape[0], 64, 64, 3)
        assert resized.fps == video.fps

    def test_resize_larger(self):
        """Test resizing video to larger dimensions."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        resized = video.resize(256, 256)

        assert resized.width == 256
        assert resized.height == 256

    def test_resize_noncontiguous_frames_to_different_aspect_ratio(self, tmp_path):
        frames = np.empty((2, 8, 12, 3), dtype=np.uint8)
        frames[0] = (240, 10, 0)
        frames[1] = (0, 20, 230)
        source = tmp_path / "video.mp4"
        video = Video(uri=source, data=frames[:, :, ::-1], fps=10)

        resized = video.resize(5, 9)

        assert resized.uri == source
        assert resized.fps == 10
        assert type(resized.data) is np.ndarray
        assert resized.data.shape == (2, 9, 5, 3)
        for before, after in zip(frames, resized.data):
            np.testing.assert_array_equal(after, np.broadcast_to(before[0, 0], after.shape))

    @pytest.mark.parametrize("width,height", [(0, 8), (8, -1)])
    def test_resize_rejects_nonpositive_size(self, width, height):
        video = Video(data=np.zeros((1, 8, 8, 3), dtype=np.uint8))
        with pytest.raises(ValueError, match="Resize dimensions must be positive"):
            video.resize(width, height)

    def test_resize_without_data_raises(self):
        """Test that resizing without data raises ValueError."""
        video = Video()
        with pytest.raises(ValueError, match="data is not set"):
            video.resize(64, 64)


class TestVideoAudioDuration:
    """Tests for audio duration adjustment in video merging."""

    def test_audio_shorter_than_video_loop_mode(self):
        """Test that shorter audio is looped to match video duration."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        # Create a very short audio (0.5 seconds)
        audio = Audio()
        audio.sample_rate = 22050
        short_duration_samples = int(audio.sample_rate * 0.5)  # 0.5 seconds
        audio.data = np.random.randn(short_duration_samples).astype(np.float32) * 0.1

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "looped.mp4"
            combined = Video.combine_video_audio(
                video, audio, str(output_path), audio_mode="loop"
            )

            assert output_path.exists()
            assert combined.has_audio is True
            # Video duration should be preserved
            assert (
                abs(combined.duration - video.duration) < 0.5
            )  # Allow small tolerance

    def test_audio_shorter_than_video_silence_mode(self):
        """Test that shorter audio is padded with silence to match video duration."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        # Create a very short audio (0.5 seconds)
        audio = Audio()
        audio.sample_rate = 22050
        short_duration_samples = int(audio.sample_rate * 0.5)  # 0.5 seconds
        audio.data = np.random.randn(short_duration_samples).astype(np.float32) * 0.1

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "padded.mp4"
            combined = Video.combine_video_audio(
                video, audio, str(output_path), audio_mode="silence"
            )

            assert output_path.exists()
            assert combined.has_audio is True
            # Video duration should be preserved
            assert abs(combined.duration - video.duration) < 0.5

    def test_merge_audio_with_loop_mode(self):
        """Test merge_audio method with loop mode."""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        # Create a short audio
        audio = Audio()
        audio.sample_rate = 22050
        short_duration_samples = int(audio.sample_rate * 0.5)
        audio.data = np.random.randn(short_duration_samples).astype(np.float32) * 0.1

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "merged_looped.mp4"
            merged = video.merge_audio(audio, str(output_path), audio_mode="loop")

            assert output_path.exists()
            assert merged.has_audio is True
            assert merged.fps == video.fps

    def test_merge_audio_saved_file_contains_audio_stream(self):
        """merge_audio 写入的路径必须是带音轨的容器，不能仅为视频重编码。"""
        video_path = ASSETS_DIR / "example.mp4"
        video = Video(uri=str(video_path)).load()

        audio = Audio()
        audio.sample_rate = 22050
        duration_samples = int(audio.sample_rate * float(video.duration))
        audio.data = np.random.randn(duration_samples).astype(np.float32) * 0.1

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "merged_with_audio.mp4"
            video.merge_audio(audio, str(output_path), audio_mode="loop")

            with av.open(str(output_path)) as container:
                audio_streams = [s for s in container.streams if s.type == "audio"]
                assert len(audio_streams) >= 1

    @pytest.mark.parametrize("use_merge", [False, True])
    def test_stereo_mux_and_extract_preserve_channel_order(self, tmp_path, use_merge):
        video = Video(uri=str(ASSETS_DIR / "example.mp4")).load()
        sample_rate = 24000
        times = np.arange(sample_rate // 4, dtype=np.float32) / sample_rate
        left = 0.2 * np.sin(2 * np.pi * 440 * times)
        audio = Audio(data=np.stack([left, np.zeros_like(left)]), sample_rate=sample_rate)
        path = str(tmp_path / "stereo.mp4")
        if use_merge:
            output = video.merge_audio(audio, path)
        else:
            output = Video.combine_video_audio(video, audio, path)

        restored = output.extract_audio()
        assert type(restored) is Audio
        assert restored.sample_rate == sample_rate
        assert restored.data.shape[0] == 2
        assert np.max(np.abs(restored.data[0])) > 0.1
        assert np.max(np.abs(restored.data[1])) < 0.01


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
