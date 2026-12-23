"""Critical 6件の回帰試験。カメラ・GUI・実際の演習記録は使わない。"""
import contextlib
import io
import multiprocessing
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import capture
import receipt
from video_input import read_frame


class Video:
    """読み取り回数に上限を設け、巻き戻し失敗時の無限ループを検出する。"""

    def __init__(self, count, rewind=True, readable=True):
        self.count = count
        self.rewind = rewind
        self.readable = readable
        self.index = self.reads = self.seeks = 0
        self.closed = False

    def isOpened(self):
        return not self.closed

    def get(self, prop):
        return 0

    def read(self):
        self.reads += 1
        if self.reads > 20:
            raise AssertionError("動画の再読込が止まらない")
        if self.index >= self.count:
            return False, None
        self.index += 1
        return True, np.full((240, 320, 3), self.index * 10, np.uint8)

    def set(self, prop, value):
        self.seeks += 1
        if self.rewind and self.readable:
            self.index = 0
        return self.rewind

    def release(self):
        self.closed = True


class PlaybackTests(unittest.TestCase):
    def play(self, video, keys, app=capture):
        frames = []

        def display(name, image):
            frames.append(int(image[120, 160, 0]))

        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(sys, "argv", ["demo", "test.avi", "--no-record"]))
            stack.enter_context(patch.object(cv2, "VideoCapture", return_value=video))
            stack.enter_context(patch.object(cv2, "imshow", display))
            stack.enter_context(patch.object(cv2, "destroyAllWindows"))
            if app is capture:
                stack.enter_context(patch.object(capture, "create_window"))
                stack.enter_context(patch.object(capture, "window_size", return_value=None))
                stack.enter_context(patch.object(capture, "SHOW_HELP_AT_START", False))
                stack.enter_context(patch.object(capture, "read_key", side_effect=keys))
                stack.enter_context(patch.object(cv2, "waitKey", return_value=-1))
            else:
                stack.enter_context(patch.object(app, "create_landmarker", return_value=None))
                stack.enter_context(patch.object(cv2, "waitKey", side_effect=keys))
            app.main()
        self.assertTrue(video.closed)
        return frames

    def test_paused_parameter_keys_and_step(self):
        frames = self.play(Video(12), [" ", "RIGHT", "LEFT", ",", ".", None, " ", None, "\r", None, "q"])
        self.assertEqual(frames[:7], [frames[0]] * 7)
        self.assertEqual(frames[7:], [frames[0]+10, frames[0]+10, frames[0]+20])

    def test_paused_flow_views_use_same_frames(self):
        pairs = []

        def flow(prev, cur):
            pairs.append((int(prev[0, 0]), int(cur[0, 0]), cur.shape))
            return np.zeros((*cur.shape, 2), np.float32)

        with patch.object(capture, "farneback", flow):
            self.play(Video(10), ["f", " ", "RIGHT", None, "LEFT", None, "q"])
        self.assertEqual(len(set(pair[:2] for pair in pairs[1:])), 1)
        self.assertEqual({pair[2] for pair in pairs}, {(120, 160), (240, 320)})

    def test_unreadable_after_seek(self):
        for rewind in (True, False):
            with self.subTest(rewind=rewind):
                v = Video(1, rewind, readable=False)
                self.assertEqual(self.play(v, [None]), [10])
                self.assertEqual(v.seeks, 1)

    def test_normal_loop_and_paused_wrap(self):
        self.assertEqual(self.play(Video(2), [None, " ", " ", None, "q"]), [10, 20, 20, 10])
        self.assertEqual(self.play(Video(1), [None, None, "q"]), [10, 10])

    def test_camera_failure_never_seeks(self):
        video = Video(0)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(read_frame(video, is_file=False), (False, None))
        self.assertEqual(video.seeks, 0)

    def test_seek_exception_exits_cleanly(self):
        video = Video(1)
        video.set = Mock(side_effect=cv2.error("seek error"))
        self.assertEqual(self.play(video, [None]), [10])
        video.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 0)

    def test_real_single_frame_avi(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "single.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, (320, 240))
            if not writer.isOpened():
                self.skipTest("MJPG 書き込み非対応")
            writer.write(np.full((240, 320, 3), 80, np.uint8))
            writer.release()
            cap = cv2.VideoCapture(path)
            self.addCleanup(cap.release)
            self.assertTrue(cap.isOpened())
            # バックエンドによっては1コマのファイルでも正常に巻き戻せる。
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(read_frame(cap, True)[0])
                ok, img = read_frame(cap, True)
            if ok:
                self.assertEqual(img.shape, (240, 320, 3))
            else:
                self.assertIsNone(img)
            cap.release()

    def test_mediapipe_rewind(self):
        try:
            import mediapipe_demo as demo
        except (ImportError, SystemExit):
            self.skipTest("MediaPipe 未導入")
        for rewind in (True, False):
            with self.subTest(rewind=rewind):
                v = Video(1, rewind, readable=False)
                self.assertEqual(self.play(v, [-1], demo), [10])
                self.assertEqual(v.seeks, 1)
        self.assertEqual(self.play(Video(2), [-1, -1, ord("q")], demo), [10, 20, 10])


class HogTests(unittest.TestCase):
    def test_undersized_frames_do_not_enter_detector(self):
        for w, h in [(63, 128), (64, 127), (80, 60), (1280, 240), (2000, 1)]:
            with self.subTest(size=(w, h)):
                img = np.zeros((h, w, 3), np.uint8)
                st = capture.State(img.shape)
                st.hog = Mock(winSize=(64, 128))
                st.hog.detectMultiScale.return_value = ([], [])
                result = capture.proc_pedestrian(img, st)
                st.hog.detectMultiScale.assert_not_called()
                self.assertEqual(result.shape, img.shape)

    def test_native_hog_boundaries(self):
        # 修正前は Python 例外にすらならない場合があるため隔離する。
        code = """
import capture, numpy as np
for w,h in [(64,64), (80,60), (160,120), (64,128), (320,240)]:
    img = np.zeros((h,w,3), np.uint8)
    st = capture.State(img.shape)
    result = capture.proc_pedestrian(img, st)
    assert result.shape == img.shape
    if w >= 64 and h >= 128:
        assert st.found == 0
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], timeout=20,
                                cwd=Path(capture.__file__).parent, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_detection_panel(self):
        for w, h in [(64, 128), (153, 200), (154, 200), (180, 320), (240, 240), (320, 240), (640, 360)]:
            with self.subTest(size=(w, h)):
                img = np.zeros((h, w, 3), np.uint8)
                st = capture.State(img.shape)
                self.assertTrue(capture.load_hog(st))
                view = img.copy()
                capture.draw_person_hog(view, img, (0, 0, 64, 128), st)
                self.assertEqual(bool(view.any()), w >= 154)

    def test_detection_box_survives_without_panel(self):
        img = np.zeros((160, 100, 3), np.uint8)
        st = capture.State(img.shape)
        st.hog = Mock(winSize=(64, 128))
        st.hog.detectMultiScale.return_value = ([(5, 10, 64, 128)], [1.0])
        result = capture.proc_pedestrian(img, st)
        self.assertEqual(st.found, 1)
        st.hog.compute.assert_not_called()
        self.assertEqual(tuple(result[138, 40]), (0, 255, 255))


@contextlib.contextmanager
def isolated_records(folder):
    with patch.object(receipt, "RECEIPT_DIR", folder), \
            patch.object(receipt, "ensure_install_id", return_value={}), \
            patch.object(receipt, "machine_hash", return_value=("test", False)):
        yield


def writer(folder, script, barrier, ready, start, finished):
    # 先に読んだ側を一時停止し、もう一方の保存と競合させる。
    with isolated_records(folder):
        rec = receipt.Recorder(script, "TEST", [script])
        rec.record(script, np.zeros((8, 8, 3), np.uint8))
        barrier.wait(10)
        encode = receipt.encode_body

        def delay(data):
            ready.set()
            if not start.wait(10):
                raise TimeoutError("second writer unavailable")
            finished.wait(1)
            return encode(data)

        if script == "capture":
            with patch.object(receipt, "encode_body", delay):
                rec.save()
        else:
            if not ready.wait(10):
                raise TimeoutError("first writer unavailable")
            start.set()
            rec.save()
            finished.set()


class ReceiptTests(unittest.TestCase):
    def test_unreadable_record_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder, isolated_records(folder):
            rec = receipt.Recorder("capture", "TEST", [])
            rec.record("color", np.zeros((8, 8, 3), np.uint8))
            path = Path(receipt.record_path("TEST"))
            path.write_bytes(b"unreadable")
            with self.assertRaises(OSError):
                rec.save()
            self.assertEqual(path.read_bytes(), b"unreadable")
            self.assertEqual(rec.saves, 0)

    def test_concurrent_save(self):
        ctx = multiprocessing.get_context("spawn")
        events = [ctx.Barrier(2), ctx.Event(), ctx.Event(), ctx.Event()]
        with tempfile.TemporaryDirectory() as folder, isolated_records(folder):
            jobs = [ctx.Process(target=writer, args=(folder, name, *events))
                    for name in ("capture", "flann")]
            try:
                for job in jobs:
                    job.start()
                for job in jobs:
                    job.join(25)
                    self.assertEqual(job.exitcode, 0)
            finally:
                for job in jobs:
                    if job.is_alive():
                        job.terminate()
                        job.join()
            data, status = receipt.load_record("TEST")
            self.assertEqual(status, "ok")
            self.assertCountEqual([s["script"] for s in data["sessions"]], ["capture", "flann"])
            self.assertEqual(set(data["catalogs"]), {"capture", "flann"})

    def test_autosave_failure_does_not_stop_program(self):
        with tempfile.TemporaryDirectory() as folder, isolated_records(folder):
            rec = receipt.Recorder("capture", "TEST", [])
            frame = np.zeros((8, 8, 3), np.uint8)
            rec.record("color", frame)
            Path(receipt.record_path("TEST")).write_bytes(b"unreadable")
            rec.last_save = 0                                   # 次の record() で自動保存させる
            with contextlib.redirect_stdout(io.StringIO()) as out:
                rec.record("color", frame)                      # 例外を出さずに続ける
            self.assertIn("保存できませんでした", out.getvalue())
            self.assertEqual(Path(receipt.record_path("TEST")).read_bytes(), b"unreadable")

    def test_failed_replace_preserves_previous_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as folder, isolated_records(folder):
            rec = receipt.Recorder("capture", "TEST", [])
            frame = np.zeros((8, 8, 3), np.uint8)
            rec.record("color", frame)
            path, _ = rec.save()
            previous = Path(path).read_bytes()
            rec.record("color", frame)
            with patch.object(receipt.os, "replace", side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    rec.save()
            self.assertEqual(Path(path).read_bytes(), previous)
            self.assertFalse(list(Path(folder).glob("*.tmp")))
            rec.save()
            data, status = receipt.load_record("TEST")
            self.assertEqual(status, "ok")
            self.assertEqual([s["frames"] for s in data["sessions"]], [2])


class SnapshotTests(unittest.TestCase):
    def test_snapshot_is_stamped_and_recorded(self):
        with tempfile.TemporaryDirectory() as folder, isolated_records(folder), \
                patch.object(receipt, "SNAPSHOT_DIR", str(Path(folder) / "snapshots")):
            rec = receipt.Recorder("capture", "TEST", [])
            frame = np.full((240, 320, 3), 128, np.uint8)
            rec.record("color", frame)
            path = receipt.save_snapshot(frame, "capture", rec, "color")
            self.assertTrue(Path(path).name.startswith("capture_TEST_"))
            img = cv2.imread(path)
            self.assertEqual(img.shape, frame.shape)
            self.assertLess(int(img[-3:, -40:].mean()), 100)         # 右下に暗い帯と文字が入る
            self.assertEqual(len(rec.snapshots), 1)
            self.assertEqual(rec.snapshots[0]["proc"], "color")
            self.assertRegex(rec.snapshots[0]["code"], "^[0-9A-F]{8}$")
            rec.save()
            data, status = receipt.load_record("TEST")
            self.assertEqual(status, "ok")
            self.assertEqual(data["sessions"][-1]["snapshots"], rec.snapshots)

    def test_capture_key_saves_view_without_recording(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(receipt, "SNAPSHOT_DIR", folder):
            PlaybackTests.play(PlaybackTests(), Video(5), [None, None, "C", None, "q"])
            files = list(Path(folder).glob("capture_*.jpg"))
            self.assertEqual(len(files), 1)
            self.assertIsNotNone(cv2.imread(str(files[0])))


if __name__ == "__main__":
    unittest.main()
