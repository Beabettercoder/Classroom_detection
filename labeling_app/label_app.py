from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.io import ensure_parent


DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "annotations" / "p1_clip_manifest.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "annotations" / "p1_clip_labels.csv"
LABEL_COLUMNS = [
    "sample_id",
    "video_id",
    "track_id",
    "start_time",
    "end_time",
    "video_path",
    "label",
    "note",
]
MANIFEST_COLUMNS = [
    "sample_id",
    "video_id",
    "track_id",
    "start_time",
    "end_time",
    "video_path",
]


@dataclass(frozen=True)
class Sample:
    sample_id: str
    video_id: str
    track_id: int
    start_time: float
    end_time: float
    video_path: Path
    video_path_text: str


def _resolve_project_path(value: object) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _find_manifest_path(manifest_arg: str | None, clips_dir: str | None) -> Path:
    if manifest_arg:
        return _resolve_project_path(manifest_arg)

    if clips_dir:
        clips_path = _resolve_project_path(clips_dir)
        same_dir_manifest = clips_path / "p1_clip_manifest.csv"
        if same_dir_manifest.exists():
            return same_dir_manifest

    return DEFAULT_MANIFEST


def _load_manifest(manifest_path: Path, clips_dir: Path | None = None) -> list[Sample]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path)
    missing = [column for column in MANIFEST_COLUMNS if column not in manifest_df.columns]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Manifest file is missing required columns: {missing_text}")

    samples: list[Sample] = []
    missing_files: list[str] = []
    for row in manifest_df.to_dict("records"):
        sample_id = str(row["sample_id"])
        clip_path = None
        if clips_dir is not None:
            candidate = clips_dir / f"{sample_id}.mp4"
            if candidate.exists():
                clip_path = candidate

        if clip_path is None:
            candidate = _resolve_project_path(row["video_path"])
            if candidate.exists():
                clip_path = candidate

        if clip_path is None:
            missing_files.append(sample_id)
            continue

        samples.append(
            Sample(
                sample_id=sample_id,
                video_id=str(row["video_id"]),
                track_id=int(row["track_id"]),
                start_time=float(row["start_time"]),
                end_time=float(row["end_time"]),
                video_path=clip_path.resolve(),
                video_path_text=str(row["video_path"]),
            )
        )

    if missing_files:
        preview = ", ".join(missing_files[:5])
        raise FileNotFoundError(f"Some clip files listed in the manifest are missing: {preview}")
    if not samples:
        raise ValueError("No samples were loaded from the manifest.")
    return samples


def _load_results(output_path: Path) -> pd.DataFrame:
    if not output_path.exists():
        return pd.DataFrame(columns=LABEL_COLUMNS)

    results_df = pd.read_csv(output_path)
    for column in LABEL_COLUMNS:
        if column not in results_df.columns:
            results_df[column] = ""

    results_df = results_df[LABEL_COLUMNS].copy()
    if not results_df.empty:
        results_df["sample_id"] = results_df["sample_id"].astype(str)
        results_df = results_df.drop_duplicates(subset=["sample_id"], keep="last").reset_index(drop=True)
        results_df["track_id"] = pd.to_numeric(results_df["track_id"], errors="coerce").fillna(-1).astype(int)
        results_df["start_time"] = pd.to_numeric(results_df["start_time"], errors="coerce").fillna(0.0).astype(float)
        results_df["end_time"] = pd.to_numeric(results_df["end_time"], errors="coerce").fillna(0.0).astype(float)
        results_df["label"] = pd.to_numeric(results_df["label"], errors="coerce").fillna(-1).astype(int)
        results_df["note"] = results_df["note"].fillna("").astype(str)
        results_df["video_id"] = results_df["video_id"].astype(str)
        results_df["video_path"] = results_df["video_path"].astype(str)
    return results_df


def _write_results_atomic(output_path: Path, results_df: pd.DataFrame) -> None:
    ensure_parent(output_path)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    results_df.to_csv(temp_path, index=False, encoding="utf-8")
    temp_path.replace(output_path)


def _load_clip_frames(clip_path: Path) -> tuple[list, int]:
    capture = cv2.VideoCapture(str(clip_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open clip: {clip_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 10.0
    interval_ms = max(int(round(1000.0 / float(fps))), 1)
    frames = []

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()

    if not frames:
        raise RuntimeError(f"No frames were decoded from clip: {clip_path}")
    return frames, interval_ms


def _run_app(samples: list[Sample], output_path: Path) -> None:
    try:
        from PyQt5.QtCore import Qt, QTimer
        from PyQt5.QtGui import QImage, QKeySequence, QPixmap
        from PyQt5.QtWidgets import QApplication, QLabel, QMainWindow, QProgressBar, QVBoxLayout, QWidget
    except ImportError as exc:
        raise ImportError("PyQt5 is required to run labeling_app\\label_app.py. Install it with pip install PyQt5>=5.15.") from exc

    class LabelingWindow(QMainWindow):
        def __init__(self, loaded_samples: list[Sample], labels_output_path: Path) -> None:
            super().__init__()
            self.samples = loaded_samples
            self.output_path = labels_output_path
            self.sample_index_by_id = {sample.sample_id: index for index, sample in enumerate(self.samples)}
            self.results_df = _load_results(self.output_path)
            self.completed_ids = set(self.results_df["sample_id"].astype(str).tolist())
            self.current_index = self._find_next_unlabeled(0)
            self.current_frames: list = []
            self.current_frame_index = 0
            self.current_interval_ms = 100
            self.is_paused = False
            self.last_action_text = ""

            self.setWindowTitle("P1 Clip 标注器")
            self.resize(520, 760)

            central_widget = QWidget(self)
            self.setCentralWidget(central_widget)
            layout = QVBoxLayout(central_widget)

            self.video_label = QLabel("加载中...", self)
            self.video_label.setAlignment(Qt.AlignCenter)
            self.video_label.setFixedSize(400, 400)
            self.video_label.setStyleSheet("background-color: black; color: white;")
            layout.addWidget(self.video_label, alignment=Qt.AlignCenter)

            self.sample_id_label = QLabel(self)
            self.video_id_label = QLabel(self)
            self.track_id_label = QLabel(self)
            self.start_label = QLabel(self)
            self.end_label = QLabel(self)
            self.progress_label = QLabel(self)
            self.last_action_label = QLabel(self)

            for widget in (
                self.sample_id_label,
                self.video_id_label,
                self.track_id_label,
                self.start_label,
                self.end_label,
                self.progress_label,
                self.last_action_label,
            ):
                layout.addWidget(widget)

            self.progress_bar = QProgressBar(self)
            self.progress_bar.setMinimum(0)
            self.progress_bar.setMaximum(len(self.samples))
            layout.addWidget(self.progress_bar)

            self.help_label = QLabel(
                "快捷键: 1=专注  0=不专注  s=跳过  u=撤销  space=暂停/继续  r=重播  q=退出",
                self,
            )
            layout.addWidget(self.help_label)

            self.timer = QTimer(self)
            self.timer.timeout.connect(self._advance_frame)

            self._load_current_sample()

        def _find_next_unlabeled(self, start_index: int) -> int:
            for index in range(max(start_index, 0), len(self.samples)):
                if self.samples[index].sample_id not in self.completed_ids:
                    return index
            return len(self.samples)

        def _set_done_state(self) -> None:
            self.timer.stop()
            self.current_frames = []
            self.current_frame_index = 0
            self.video_label.setText("全部样本已标注完成")
            self._update_info_labels()

        def _update_info_labels(self) -> None:
            completed_count = len(self.results_df)
            self.progress_bar.setValue(completed_count)
            self.progress_label.setText(f"进度: {min(self.current_index + 1, len(self.samples))} / {len(self.samples)}")
            self.last_action_label.setText(f"最近动作: {self.last_action_text or '-'}")

            if self.current_index >= len(self.samples):
                self.sample_id_label.setText("sample_id: -")
                self.video_id_label.setText("video_id: -")
                self.track_id_label.setText("track_id: -")
                self.start_label.setText("start_time: -")
                self.end_label.setText("end_time: -")
                return

            sample = self.samples[self.current_index]
            self.sample_id_label.setText(f"sample_id: {sample.sample_id}")
            self.video_id_label.setText(f"video_id: {sample.video_id}")
            self.track_id_label.setText(f"track_id: {sample.track_id}")
            self.start_label.setText(f"start_time: {sample.start_time:.3f}")
            self.end_label.setText(f"end_time: {sample.end_time:.3f}")

        def _display_frame(self) -> None:
            if not self.current_frames:
                return

            frame = self.current_frames[self.current_frame_index]
            height, width, channels = frame.shape
            image = QImage(frame.data, width, height, channels * width, QImage.Format_RGB888).copy()
            pixmap = QPixmap.fromImage(image)
            self.video_label.setPixmap(pixmap)

        def _advance_frame(self) -> None:
            if self.is_paused or not self.current_frames:
                return

            self._display_frame()
            self.current_frame_index = (self.current_frame_index + 1) % len(self.current_frames)

        def _load_current_sample(self) -> None:
            if self.current_index >= len(self.samples):
                self._set_done_state()
                return

            sample = self.samples[self.current_index]
            self.current_frames, self.current_interval_ms = _load_clip_frames(sample.video_path)
            self.current_frame_index = 0
            self.is_paused = False
            self.timer.start(self.current_interval_ms)
            self._update_info_labels()
            self._display_frame()

        def _save_label(self, label_value: int) -> None:
            if self.current_index >= len(self.samples):
                return

            sample = self.samples[self.current_index]
            new_row = pd.DataFrame(
                [
                    {
                        "sample_id": sample.sample_id,
                        "video_id": sample.video_id,
                        "track_id": sample.track_id,
                        "start_time": round(sample.start_time, 3),
                        "end_time": round(sample.end_time, 3),
                        "video_path": sample.video_path_text,
                        "label": int(label_value),
                        "note": "",
                    }
                ],
                columns=LABEL_COLUMNS,
            )

            self.results_df = pd.concat([self.results_df, new_row], ignore_index=True)
            self.completed_ids.add(sample.sample_id)
            _write_results_atomic(self.output_path, self.results_df)

            label_text = {1: "1", 0: "0", -1: "-1"}.get(int(label_value), str(label_value))
            self.last_action_text = f"{sample.sample_id} -> {label_text}"
            self.current_index = self._find_next_unlabeled(self.current_index + 1)
            self._load_current_sample()

        def _undo_last_action(self) -> None:
            if self.results_df.empty:
                self.last_action_text = "没有可撤销的记录"
                self._update_info_labels()
                return

            removed_row = self.results_df.iloc[-1].to_dict()
            self.results_df = self.results_df.iloc[:-1].reset_index(drop=True)
            removed_sample_id = str(removed_row["sample_id"])
            self.completed_ids.discard(removed_sample_id)
            _write_results_atomic(self.output_path, self.results_df)

            self.current_index = self.sample_index_by_id.get(removed_sample_id, self._find_next_unlabeled(0))
            self.last_action_text = f"撤销 {removed_sample_id}"
            self._load_current_sample()

        def keyPressEvent(self, event) -> None:  # type: ignore[override]
            key = event.key()

            if key == Qt.Key_1:
                self._save_label(1)
                return
            if key == Qt.Key_0:
                self._save_label(0)
                return
            if key == Qt.Key_S:
                self._save_label(-1)
                return
            if key == Qt.Key_U:
                self._undo_last_action()
                return
            if key == Qt.Key_Q:
                self.close()
                return
            if key == Qt.Key_Space:
                self.is_paused = not self.is_paused
                self.last_action_text = "暂停" if self.is_paused else "继续播放"
                self._update_info_labels()
                return
            if key == Qt.Key_R:
                self.current_frame_index = 0
                self._display_frame()
                self.last_action_text = "从头重播"
                self._update_info_labels()
                return

            if event.matches(QKeySequence.Quit):
                self.close()
                return

            super().keyPressEvent(event)

        def closeEvent(self, event) -> None:  # type: ignore[override]
            self.timer.stop()
            super().closeEvent(event)

    app = QApplication(sys.argv)
    window = LabelingWindow(samples, output_path)
    window.show()
    app.exec_()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple PyQt5 labeler for P1 3-second mp4 clips.")
    parser.add_argument("--manifest", default=None, help="Manifest CSV path. Defaults to data/annotations/p1_clip_manifest.csv.")
    parser.add_argument("--clips-dir", default=None, help="Optional clip directory shortcut. Uses sample_id.mp4 together with the manifest.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output CSV path for manual labels.")
    args = parser.parse_args()

    manifest_path = _find_manifest_path(args.manifest, args.clips_dir)
    clips_dir = _resolve_project_path(args.clips_dir) if args.clips_dir else None
    output_path = _resolve_project_path(args.output)

    samples = _load_manifest(manifest_path, clips_dir=clips_dir)
    _run_app(samples, output_path)


if __name__ == "__main__":
    main()
