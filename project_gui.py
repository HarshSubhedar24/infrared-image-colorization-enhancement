"""PySide6 desktop interface for Landsat scene processing."""

from __future__ import annotations

from datetime import datetime
from html import escape
import re
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QThread, QUrl, Qt, Signal, Slot
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QDesktopServices,
    QPalette,
    QPixmap,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from run_pipeline import STAGES, run_pipeline, validate_scene_inputs


PROJECT_TITLE = "Infrared Image Colorization and Enhancement"
STAGE_DESCRIPTIONS = {
    "RGB preparation": "Combining Landsat B2, B3, and B4 into the visible RGB image.",
    "Thermal preprocessing": "Converting and preparing the Landsat ST_B10 thermal band.",
    "ESRGAN inference": "Enhancing the thermal image using the shared ESRGAN model.",
    "Pix2Pix thermal alignment": "Aligning enhanced thermal data to the RGB image grid.",
    "Pix2Pix inference": "Fusing visible RGB guidance with enhanced thermal data.",
}


class PipelineWorker(QObject):
    """Run the synchronous processing pipeline outside the GUI thread."""

    stage_changed = Signal(str, str, int, int)
    output_received = Signal(str)
    succeeded = Signal(str)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, scene_directory: Path) -> None:
        super().__init__()
        self.scene_directory = scene_directory

    @Slot()
    def run(self) -> None:
        try:
            output_directory = run_pipeline(
                self.scene_directory,
                stage_callback=self.stage_changed.emit,
                output_callback=self.output_received.emit,
                show_preview=False,
            )
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")
        else:
            self.succeeded.emit(str(output_directory))
        finally:
            self.finished.emit()


class ImagePreview(QLabel):
    """Keep a source image scaled to fit its current display area."""

    def __init__(self, placeholder: str = "") -> None:
        super().__init__(placeholder)
        self._source_pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def set_image(self, image_path: Path, fallback: str) -> None:
        pixmap = QPixmap(str(image_path))
        if pixmap.isNull():
            self._source_pixmap = None
            self.setText(f"{fallback}\nCould not load image")
            return
        self._source_pixmap = pixmap
        self.setText("")
        self.setToolTip(str(image_path))
        self._update_scaled_image()

    def clear_image(self, message: str) -> None:
        self._source_pixmap = None
        self.clear()
        self.setText(message)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_scaled_image()

    def _update_scaled_image(self) -> None:
        if self._source_pixmap is None:
            return
        self.setPixmap(
            self._source_pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class ProjectWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.scene_directory: Path | None = None
        self.output_directory: Path | None = None
        self.pipeline_thread: QThread | None = None
        self.pipeline_worker: PipelineWorker | None = None
        self.stage_states: dict[str, str] = {}

        self.setWindowTitle(PROJECT_TITLE)
        self.resize(1120, 780)
        self.setMinimumSize(900, 650)

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self._build_scene_tab()
        self._build_processing_tab()
        self._build_live_output_tab()
        self._build_results_tab()
        self._set_running(False)

    def _build_scene_tab(self) -> None:
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 30, 32, 30)
        layout.setSpacing(20)

        title = QLabel(PROJECT_TITLE)
        title.setObjectName("pageTitle")
        title.setWordWrap(True)
        eyebrow = QLabel("LANDSAT 8/9 · THERMAL + VISIBLE FUSION")
        eyebrow.setObjectName("eyebrow")
        description = QLabel(
            "Turn a Landsat scene into an enhanced thermal raster and a "
            "Pix2Pix RGB–thermal fusion product."
        )
        description.setObjectName("mutedText")
        description.setWordWrap(True)

        self.scene_path_label = QLabel("No scene selected")
        self.scene_path_label.setObjectName("pathLabel")
        self.scene_path_label.setWordWrap(True)
        self.scene_path_label.setMinimumHeight(48)
        self.scene_path_label.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self.select_scene_button = QPushButton("Select Landsat scene")
        self.select_scene_button.setObjectName("secondaryButton")
        self.select_scene_button.clicked.connect(self._select_scene)

        scene_row = QHBoxLayout()
        scene_row.setSpacing(12)
        scene_row.addWidget(self.scene_path_label, 1)
        scene_row.addWidget(self.select_scene_button)

        self.validation_label = QLabel("Select a scene to begin.")
        self.validation_label.setObjectName("statusLabel")
        self.validation_label.setWordWrap(True)
        self.validate_button = QPushButton("Validate scene")
        self.validate_button.setObjectName("secondaryButton")
        self.validate_button.clicked.connect(self._validate_scene)
        self.run_button = QPushButton("Run processing")
        self.run_button.setObjectName("primaryButton")
        self.run_button.clicked.connect(self._start_pipeline)

        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        action_row.addWidget(self.validate_button)
        action_row.addWidget(self.run_button)
        action_row.addStretch(1)

        self.open_output_button = QPushButton("Open output folder")
        self.open_output_button.setObjectName("linkButton")
        self.open_output_button.clicked.connect(self._open_output_folder)
        self.open_output_button.setEnabled(False)

        scene_card = self._create_card("01  Select a scene")
        scene_card_layout = scene_card.layout()
        scene_card_layout.addWidget(QLabel(
            "Choose the folder containing the Landsat SR_B2, SR_B3, SR_B4, and ST_B10 bands."
        ))
        scene_card_layout.addLayout(scene_row)
        scene_card_layout.addWidget(self.validation_label)
        scene_card_layout.addLayout(action_row)

        flow_card = self._create_card("02  Processing workflow")
        flow_card_layout = flow_card.layout()
        flow_label = QLabel(
            "RGB preparation   →   Thermal preprocessing   →   ESRGAN   →   "
            "Grid alignment   →   Pix2Pix fusion"
        )
        flow_label.setObjectName("workflowText")
        flow_label.setWordWrap(True)
        flow_card_layout.addWidget(flow_label)

        layout.addWidget(title)
        layout.addWidget(eyebrow)
        layout.addWidget(description)
        layout.addWidget(scene_card)
        layout.addWidget(flow_card)
        layout.addWidget(self.open_output_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addStretch(1)
        self.tabs.addTab(page, "Scene")

    def _build_processing_tab(self) -> None:
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)

        self.current_stage_label = QLabel("Ready to process.")
        self.current_stage_label.setObjectName("sectionTitle")
        self.stage_description_label = QLabel(
            "Select a scene and start processing to see pipeline progress."
        )
        self.stage_description_label.setObjectName("mutedText")
        self.stage_description_label.setWordWrap(True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, len(STAGES))
        self.progress_bar.setValue(0)
        self.stage_progress_label = QLabel("Stage progress")
        self.stage_progress_label.setObjectName("sectionTitle")
        self.stage_progress_bar = QProgressBar()
        self.stage_progress_bar.setRange(0, 1)
        self.stage_progress_bar.setValue(0)
        self.stage_progress_bar.setFormat("Waiting for processing")
        self.processing_scene_label = QLabel("Scene: not selected")
        self.processing_scene_label.setObjectName("mutedText")
        self.processing_output_label = QLabel("Output: not available")
        self.processing_output_label.setObjectName("mutedText")
        self.processing_output_label.setWordWrap(True)

        self.stage_list = QTextEdit()
        self.stage_list.setReadOnly(True)
        self.stage_list.setMaximumHeight(150)
        self.stage_list.setObjectName("stagePanel")
        self.stage_list.setPlaceholderText("Pipeline stage status will appear here.")
        self._reset_stage_rows()

        self.activity_list = QListWidget()
        self.activity_list.setObjectName("activityList")
        self.activity_list.setMaximumHeight(190)
        self.activity_list.setSpacing(3)

        status_card = self._create_card("Processing status")
        status_card.layout().addWidget(self.current_stage_label)
        status_card.layout().addWidget(self.stage_description_label)
        status_card.layout().addWidget(self.progress_bar)
        status_card.layout().addWidget(self.stage_progress_label)
        status_card.layout().addWidget(self.stage_progress_bar)
        status_card.layout().addWidget(self.stage_list)
        status_card.layout().addWidget(self.processing_scene_label)
        status_card.layout().addWidget(self.processing_output_label)

        activity_card = self._create_card("Recent activity")
        activity_card.layout().addWidget(self.activity_list)

        layout.addWidget(status_card)
        layout.addWidget(activity_card, 1)
        self.tabs.addTab(page, "Processing")

    def _build_live_output_tab(self) -> None:
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)

        heading = QLabel("Technical pipeline output")
        heading.setObjectName("sectionTitle")
        description = QLabel(
            "Detailed messages from processing scripts are available here "
            "for troubleshooting."
        )
        description.setObjectName("mutedText")
        description.setWordWrap(True)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setObjectName("logPanel")
        self.log_view.setPlaceholderText(
            "Detailed output appears here while the pipeline is running."
        )
        log_card = self._create_card("Live pipeline output")
        log_card.layout().addWidget(self.log_view)

        layout.addWidget(heading)
        layout.addWidget(description)
        layout.addWidget(log_card, 1)
        self.tabs.addTab(page, "Live Output")

    def _build_results_tab(self) -> None:
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)

        self.results_status = QLabel("Run the pipeline to view scene outputs.")
        self.results_status.setObjectName("mutedText")
        self.results_status.setWordWrap(True)
        image_row = QHBoxLayout()
        image_row.setSpacing(16)
        (
            self.thermal_image_label,
            self.open_thermal_image_button,
        ) = self._image_panel(
            "Thermal image",
            "Open thermal image",
            "Thermal_PNG/Thermal_Image.png",
            image_row,
        )
        (
            self.esrgan_comparison_label,
            self.open_esrgan_comparison_button,
        ) = self._image_panel(
            "ESRGAN before / after",
            "Open comparison image",
            "Enhanced_Thermal/Thermal_Before_After_Comparison.png",
            image_row,
        )
        (
            self.pix2pix_image_label,
            self.open_pix2pix_image_button,
        ) = self._image_panel(
            "Pix2Pix Colorized RGB",
            "Open Pix2Pix image",
            "Pix2Pix_Colorized_RGB.png",
            image_row,
        )

        self.preview_image_label = ImagePreview("Pix2Pix_Preview.png will appear here")
        self.preview_image_label.setObjectName("previewImage")
        self.preview_image_label.setMinimumSize(600, 260)

        button_row = QHBoxLayout()
        self.open_tif_button = QPushButton("Open colorized GeoTIFF")
        self.open_tif_button.clicked.connect(
            lambda: self._open_output_file("Pix2Pix_Colorized_RGB.tif")
        )
        self.open_results_folder_button = QPushButton("Open output folder")
        self.open_results_folder_button.clicked.connect(self._open_output_folder)
        for button in (
            self.open_tif_button,
            self.open_results_folder_button,
        ):
            button.setEnabled(False)
            button.setObjectName("secondaryButton")
            button_row.addWidget(button)

        results_card = self._create_card("Scene results")
        results_card.layout().addWidget(self.results_status)
        results_card.layout().addLayout(image_row)
        preview_card = self._create_card("Comparison preview")
        preview_card.layout().addWidget(self.preview_image_label, 1)
        results_card.layout().addLayout(button_row)
        layout.addWidget(results_card, 1)
        layout.addWidget(preview_card, 1)
        self.tabs.addTab(page, "Results")
        self._clear_image(self.thermal_image_label, "Thermal image")
        self._clear_image(
            self.esrgan_comparison_label,
            "ESRGAN before / after comparison",
        )
        self._clear_image(self.pix2pix_image_label, "Pix2Pix Colorized RGB")
        self._clear_image(self.preview_image_label, "Pix2Pix_Preview.png will appear here")

    def _image_panel(
        self,
        title: str,
        button_text: str,
        output_path: str,
        parent_layout: QHBoxLayout,
    ) -> tuple[ImagePreview, QPushButton]:
        panel = QFrame()
        panel.setObjectName("imageCard")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        title_label = QLabel(title)
        title_label.setObjectName("sectionTitle")
        image_label = ImagePreview()
        image_label.setObjectName("resultImage")
        image_label.setMinimumSize(300, 150)
        image_label.setMaximumHeight(150)
        open_button = QPushButton(button_text)
        open_button.setObjectName("secondaryButton")
        open_button.setEnabled(False)
        open_button.clicked.connect(
            lambda checked=False, relative_path=output_path: self._open_output_file(
                relative_path
            )
        )
        layout.addWidget(title_label)
        layout.addWidget(image_label)
        layout.addWidget(open_button)
        parent_layout.addWidget(panel, 1)
        return image_label, open_button

    @staticmethod
    def _create_card(title: str) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        heading = QLabel(title)
        heading.setObjectName("cardTitle")
        layout.addWidget(heading)
        return card

    @staticmethod
    def _clear_image(label: QLabel, message: str) -> None:
        if isinstance(label, ImagePreview):
            label.clear_image(message)
        else:
            label.clear()
            label.setText(message)

    def _select_scene(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select Landsat scene folder",
            str(self.scene_directory or Path.home()),
        )
        if not selected:
            return
        self.scene_directory = Path(selected)
        self.scene_path_label.setText(str(self.scene_directory))
        self.validation_label.setText("Scene selected. Validate it before processing.")
        self.validation_label.setStyleSheet("")
        self.run_button.setEnabled(True)
        self.open_output_button.setEnabled(False)
        self.open_thermal_image_button.setEnabled(False)
        self.open_esrgan_comparison_button.setEnabled(False)
        self.open_pix2pix_image_button.setEnabled(False)
        self._clear_image(self.thermal_image_label, "Thermal image")
        self._clear_image(
            self.esrgan_comparison_label,
            "ESRGAN before / after comparison",
        )
        self._clear_image(self.pix2pix_image_label, "Pix2Pix Colorized RGB")
        self._clear_image(self.preview_image_label, "Pix2Pix_Preview.png will appear here")

    def _validate_scene(self) -> bool:
        if self.scene_directory is None:
            self.validation_label.setText("Select a scene folder first.")
            return False
        try:
            validate_scene_inputs(self.scene_directory)
        except (FileNotFoundError, OSError) as error:
            self.validation_label.setText(str(error))
            self.validation_label.setStyleSheet("color: #b42318;")
            return False
        self.validation_label.setText("Scene is valid: required Landsat bands found.")
        self.validation_label.setStyleSheet("color: #157347;")
        return True

    def _start_pipeline(self) -> None:
        if not self._validate_scene() or self.scene_directory is None:
            QMessageBox.warning(
                self,
                "Scene validation failed",
                "Choose a valid Landsat scene containing SR_B2, SR_B3, "
                "SR_B4, and ST_B10 before processing.",
            )
            return

        self._reset_stage_rows()
        self.progress_bar.setValue(0)
        self.current_stage_label.setText("Starting pipeline...")
        self.log_view.clear()
        self.activity_list.clear()
        self.processing_scene_label.setText(f"Scene: {self.scene_directory}")
        self.processing_output_label.setText(
            f"Output: {self.scene_directory / 'Output'}"
        )
        self.results_status.setText("Processing is running. Results will appear when it completes.")
        self.tabs.setCurrentWidget(self.tabs.widget(1))
        self._set_running(True)
        self._add_activity("Pipeline started.")

        self.pipeline_thread = QThread(self)
        self.pipeline_worker = PipelineWorker(self.scene_directory)
        self.pipeline_worker.moveToThread(self.pipeline_thread)
        self.pipeline_thread.started.connect(self.pipeline_worker.run)
        self.pipeline_worker.stage_changed.connect(self._on_stage_changed)
        self.pipeline_worker.output_received.connect(self._append_log)
        self.pipeline_worker.succeeded.connect(self._on_pipeline_succeeded)
        self.pipeline_worker.failed.connect(self._on_pipeline_failed)
        self.pipeline_worker.finished.connect(self.pipeline_thread.quit)
        self.pipeline_worker.finished.connect(self.pipeline_worker.deleteLater)
        self.pipeline_thread.finished.connect(self._on_thread_finished)
        self.pipeline_thread.finished.connect(self.pipeline_thread.deleteLater)
        self.pipeline_thread.start()

    def _reset_stage_rows(self) -> None:
        self.stage_states = {name: "pending" for name, _ in STAGES}
        self._render_stage_rows()
        self.stage_progress_bar.setRange(0, 1)
        self.stage_progress_bar.setValue(0)
        self.stage_progress_bar.setFormat("Waiting for processing")

    def _render_stage_rows(self) -> None:
        styles = {
            "pending": ("#8a98a9", "○"),
            "started": ("#147d73", "●"),
            "completed": ("#18794e", "✓"),
            "failed": ("#b42318", "✕"),
        }
        rows = []
        for stage_name, _ in STAGES:
            color, marker = styles[self.stage_states[stage_name]]
            rows.append(
                f'<div style="padding: 3px 0; color: {color};">'
                f'<b>{marker}</b>&nbsp;&nbsp;{escape(stage_name)}</div>'
            )
        self.stage_list.setHtml("".join(rows))

    @Slot(str, str, int, int)
    def _on_stage_changed(
        self,
        stage_name: str,
        status: str,
        stage_number: int,
        total_stages: int,
    ) -> None:
        if stage_name in self.stage_states:
            self.stage_states[stage_name] = status
            self._render_stage_rows()
        if status == "started":
            self.current_stage_label.setText(
                f"Current stage: {stage_name} ({stage_number}/{total_stages})"
            )
            self.stage_description_label.setText(
                STAGE_DESCRIPTIONS.get(stage_name, "Processing this pipeline stage.")
            )
            self.progress_bar.setValue(stage_number - 1)
            self.stage_progress_bar.setRange(0, 0)
            self.stage_progress_bar.setFormat("Working…")
            self._add_activity(f"Started: {stage_name}")
        elif status == "completed":
            self.progress_bar.setValue(stage_number)
            self.stage_progress_bar.setRange(0, 1)
            self.stage_progress_bar.setValue(1)
            self.stage_progress_bar.setFormat("Stage complete")
            self._add_activity(f"Completed: {stage_name}")
        elif status == "failed":
            self.current_stage_label.setText(f"Failed stage: {stage_name}")
            self._add_activity(f"Failed: {stage_name}")

    @Slot(str)
    def _append_log(self, line: str) -> None:
        self.log_view.append(line)
        tile_progress = re.search(
            r"(?:Tile progress:\s*|Pix2Pix inference:\s*tile\s*)"
            r"(\d+)\s*/\s*(\d+)",
            line,
            flags=re.IGNORECASE,
        )
        if tile_progress is not None:
            completed_tiles, total_tiles = map(int, tile_progress.groups())
            self.stage_progress_bar.setRange(0, max(total_tiles, 1))
            self.stage_progress_bar.setValue(min(completed_tiles, total_tiles))
            current_stage = next(
                (
                    name
                    for name, status in self.stage_states.items()
                    if status == "started"
                ),
                "Stage",
            )
            self.stage_progress_bar.setFormat(
                f"{current_stage}: %v / %m tiles"
            )
        if "Comparison preview saved:" in line:
            self.current_stage_label.setText(
                "ESRGAN comparison saved; pipeline continues to the next stage."
            )
            self._add_activity(
                "ESRGAN comparison saved; processing continues automatically."
            )

    def _add_activity(self, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.activity_list.addItem(f"{timestamp}  {message}")
        while self.activity_list.count() > 8:
            self.activity_list.takeItem(0)
        self.activity_list.scrollToBottom()

    @Slot(str)
    def _on_pipeline_succeeded(self, output_directory: str) -> None:
        self.output_directory = Path(output_directory)
        self.current_stage_label.setText("Pipeline completed successfully.")
        self.progress_bar.setValue(len(STAGES))
        self.results_status.setText(f"Outputs saved to: {self.output_directory}")
        self._add_activity("All processing stages completed successfully.")
        self._load_results()
        self.tabs.setCurrentIndex(3)

    @Slot(str)
    def _on_pipeline_failed(self, error_message: str) -> None:
        self.current_stage_label.setText("Pipeline failed.")
        self.results_status.setText(
            "Processing did not finish. Review the error and live output."
        )
        self._add_activity("Pipeline failed. Check Live Output for details.")
        QMessageBox.critical(
            self,
            "Processing failed",
            f"{error_message}\n\nCheck the Processing tab for stage output and "
            "confirm that the required model checkpoints are available.",
        )
        self.tabs.setCurrentIndex(1)

    @Slot()
    def _on_thread_finished(self) -> None:
        self._set_running(False)
        self.pipeline_worker = None
        self.pipeline_thread = None

    def _load_results(self) -> None:
        if self.output_directory is None:
            return
        thermal_path = self.output_directory / "Thermal_PNG" / "Thermal_Image.png"
        esrgan_comparison_path = (
            self.output_directory
            / "Enhanced_Thermal"
            / "Thermal_Before_After_Comparison.png"
        )
        colorized_path = self.output_directory / "Pix2Pix_Colorized_RGB.png"
        preview_path = self.output_directory / "Pix2Pix_Preview.png"
        self._set_image(self.thermal_image_label, thermal_path, "Thermal image")
        self._set_image(
            self.esrgan_comparison_label,
            esrgan_comparison_path,
            "ESRGAN before / after comparison",
        )
        self._set_image(self.pix2pix_image_label, colorized_path, "Pix2Pix Colorized RGB")
        self._set_image(self.preview_image_label, preview_path, "Pix2Pix_Preview.png")
        self.open_output_button.setEnabled(True)
        self.open_thermal_image_button.setEnabled(thermal_path.is_file())
        self.open_esrgan_comparison_button.setEnabled(
            esrgan_comparison_path.is_file()
        )
        self.open_pix2pix_image_button.setEnabled(colorized_path.is_file())
        self.open_tif_button.setEnabled(
            (self.output_directory / "Pix2Pix_Colorized_RGB.tif").is_file()
        )
        self.open_results_folder_button.setEnabled(True)

    @staticmethod
    def _set_image(label: ImagePreview, image_path: Path, fallback: str) -> None:
        if not image_path.is_file():
            label.clear_image(f"{fallback}\nNot available")
            return
        label.set_image(image_path, fallback)

    def _open_output_file(self, filename: str) -> None:
        if self.output_directory is None:
            return
        path = self.output_directory / filename
        if not path.is_file():
            QMessageBox.warning(self, "Output unavailable", f"File not found:\n{path}")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.warning(
                self,
                "Unable to open output",
                f"Windows could not open this file:\n{path}",
            )

    def _open_output_folder(self) -> None:
        if self.output_directory is None or not self.output_directory.is_dir():
            QMessageBox.warning(self, "Output unavailable", "No output folder is available yet.")
            return
        if not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(self.output_directory))
        ):
            QMessageBox.warning(
                self,
                "Unable to open output folder",
                f"Windows could not open this folder:\n{self.output_directory}",
            )

    def _set_running(self, running: bool) -> None:
        self.select_scene_button.setEnabled(not running)
        self.validate_button.setEnabled(not running)
        self.run_button.setEnabled(not running and self.scene_directory is not None)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.pipeline_thread is not None and self.pipeline_thread.isRunning():
            QMessageBox.information(
                self,
                "Processing in progress",
                "Wait for the current pipeline stage to finish before closing.",
            )
            event.ignore()
            return
        event.accept()


def apply_theme(application: QApplication) -> None:
    """Apply the app's light theme independently of window creation."""
    application.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#f3f6fa"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#172b4d"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#f3f6fa"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#172b4d"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#29415b"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#16877d"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    application.setPalette(palette)
    application.setStyleSheet(
        """
        QWidget {
            color: #172b4d;
            font-family: "Segoe UI";
            font-size: 10pt;
        }
        QMainWindow { background: #f3f6fa; }
        QWidget#page { background: #f3f6fa; }
        QTabWidget::pane {
            background: #f3f6fa;
            border: none;
        }
        QTabBar {
            background: #ffffff;
            border-bottom: 1px solid #dce4ee;
        }
        QTabBar::tab {
            color: #52647a;
            background: #ffffff;
            border: none;
            border-bottom: 3px solid transparent;
            padding: 13px 22px 11px 22px;
            margin-right: 4px;
        }
        QTabBar::tab:hover { color: #176b65; background: #f4f8f8; }
        QTabBar::tab:selected {
            color: #0f625c;
            background: #f3f6fa;
            border-bottom: 3px solid #16877d;
            font-weight: 600;
        }
        QLabel { background: transparent; }
        QLabel#pageTitle {
            font-size: 22pt;
            font-weight: 700;
            color: #17324d;
        }
        QLabel#eyebrow {
            color: #147d73;
            font-size: 9pt;
            font-weight: 700;
            letter-spacing: 1px;
        }
        QLabel#mutedText { color: #5b6b7f; }
        QLabel#cardTitle {
            color: #17324d;
            background: #ffffff;
            font-size: 12pt;
            font-weight: 700;
        }
        QLabel#sectionTitle {
            color: #17324d;
            font-size: 11pt;
            font-weight: 650;
        }
        QLabel#statusLabel {
            color: #53667c;
            padding: 4px 2px;
        }
        QLabel#pathLabel {
            color: #34465c;
            background: #f8fafc;
            border: 1px solid #d6e0ea;
            border-radius: 6px;
            padding: 8px 12px;
        }
        QLabel#workflowText {
            color: #315468;
            background: #f0f7f6;
            border: 1px solid #d3e9e5;
            border-radius: 6px;
            padding: 14px;
            font-weight: 600;
        }
        QFrame#card, QFrame#imageCard {
            background: #ffffff;
            border: 1px solid #e0e7ef;
            border-radius: 10px;
        }
        QFrame#card QLabel#cardTitle { border: none; }
        QLabel#resultImage, QLabel#previewImage {
            color: #6b7b8e;
            background: #ffffff;
            border: 1px solid #e0e7ef;
            border-radius: 6px;
            padding: 6px;
        }
        QPushButton {
            color: #29415b;
            min-height: 38px;
            padding: 5px 16px;
            border-radius: 6px;
            background: #ffffff;
            border: 1px solid #cbd7e3;
        }
        QPushButton:hover {
            color: #145d58;
            background: #f0f8f7;
            border-color: #9dcac4;
        }
        QPushButton:pressed { background: #e2f1ef; }
        QPushButton:disabled {
            color: #8592a2;
            background: #edf1f5;
            border-color: #e0e6ed;
        }
        QPushButton#primaryButton {
            color: #ffffff;
            background: #147d73;
            border: none;
            font-weight: 700;
        }
        QPushButton#primaryButton:hover { background: #106b63; }
        QPushButton#primaryButton:pressed { background: #0b5b54; }
        QPushButton#linkButton {
            color: #176b65;
            background: transparent;
            border: none;
            font-weight: 600;
        }
        QPushButton#linkButton:hover {
            color: #0d514d;
            background: #e8f3f1;
        }
        QProgressBar {
            color: #34465c;
            min-height: 20px;
            text-align: center;
            border: 1px solid #d6e0ea;
            border-radius: 6px;
            background: #f8fafc;
        }
        QProgressBar::chunk {
            background: #16877d;
            border-radius: 5px;
        }
        QTextEdit {
            color: #263b52;
            background: #fbfcfe;
            border: 1px solid #dce4ed;
            border-radius: 6px;
            padding: 8px;
            selection-background-color: #b7ddd7;
        }
        QListWidget {
            color: #40546b;
            background: #fbfcfe;
            border: 1px solid #dce4ed;
            border-radius: 6px;
            padding: 6px;
        }
        QListWidget::item { padding: 5px 4px; }
        """
    )


def main() -> int:
    application = QApplication(sys.argv)
    apply_theme(application)
    window = ProjectWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
