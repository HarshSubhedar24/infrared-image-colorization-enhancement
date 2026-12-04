"""PySide6 desktop interface for Landsat scene processing."""

from __future__ import annotations

from datetime import datetime
from html import escape
import re
import sys
from threading import Event
from time import monotonic
from pathlib import Path

from PySide6.QtCore import QObject, QSize, QThread, QUrl, Qt, Signal, Slot
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QDesktopServices,
    QIcon,
    QImageReader,
    QPalette,
    QPixmap,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStyle,
    QTabBar,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from run_pipeline import (
    STAGES,
    PipelineCancelledError,
    run_pipeline,
    validate_scene_inputs,
)


PROJECT_TITLE = "Infrared Image Colorization and Enhancement"
PROJECT_LOGO_PATH = (
    Path(__file__).resolve().parent / "assets" / "infrared_project_logo.png"
)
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
    cancelled = Signal()
    finished = Signal()

    def __init__(self, scene_directory: Path, cancel_event: Event) -> None:
        super().__init__()
        self.scene_directory = scene_directory
        self.cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        try:
            output_directory = run_pipeline(
                self.scene_directory,
                stage_callback=self.stage_changed.emit,
                output_callback=self.output_received.emit,
                show_preview=False,
                cancel_event=self.cancel_event,
            )
        except PipelineCancelledError:
            self.cancelled.emit()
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


class FullWidthTabBar(QTabBar):
    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        parent = self.parentWidget()
        if parent is None:
            return hint
        return QSize(max(hint.width(), parent.width()), hint.height())


class ProjectWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.scene_directory: Path | None = None
        self.scene_validated = False
        self.output_directory: Path | None = None
        self.processing_started_at: float | None = None
        self.summary_output_directory: Path | None = None
        self.pipeline_thread: QThread | None = None
        self.pipeline_worker: PipelineWorker | None = None
        self.cancel_event: Event | None = None
        self.stage_states: dict[str, str] = {}
        self.project_logo = QPixmap(str(PROJECT_LOGO_PATH))
        if self.project_logo.isNull():
            raise FileNotFoundError(f"Unable to load project logo: {PROJECT_LOGO_PATH}")

        self.setWindowTitle(PROJECT_TITLE)
        self.setWindowIcon(QIcon(self.project_logo))
        self.resize(1160, 790)
        self.setMinimumSize(1000, 680)

        self.tabs = QTabWidget()
        self.tabs.setTabBar(FullWidthTabBar(self.tabs))
        self.tabs.tabBar().setExpanding(True)
        self.setCentralWidget(self.tabs)
        self._build_home_tab()
        self._build_scene_tab()
        self._build_processing_tab()
        self._build_live_output_tab()
        self._build_summary_tab()
        self._build_results_tab()
        self._build_about_tab()
        self._set_running(False)

    def _build_home_tab(self) -> None:
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(26, 22, 26, 16)
        layout.setSpacing(14)

        hero = QHBoxLayout()
        hero.setSpacing(24)
        intro_panel = QFrame()
        intro_panel.setObjectName("homeIntroPanel")
        intro = QVBoxLayout(intro_panel)
        intro.setContentsMargins(24, 24, 24, 24)
        intro.setSpacing(16)
        eyebrow = QLabel("LANDSAT 8/9  ·  THERMAL + VISIBLE FUSION")
        eyebrow.setObjectName("eyebrow")
        title = QLabel("Infrared Image Colorization\nand Enhancement")
        title.setObjectName("homeTitle")
        title.setWordWrap(True)
        brand_row = QHBoxLayout()
        brand_row.setSpacing(14)
        logo_label = QLabel()
        logo_label.setObjectName("projectLogo")
        logo_label.setFixedSize(72, 72)
        logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_label.setPixmap(
            self.project_logo.scaled(
                68,
                68,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        brand_text = QVBoxLayout()
        brand_text.setSpacing(4)
        brand_text.addWidget(eyebrow)
        brand_text.addWidget(title)
        brand_row.addWidget(logo_label)
        brand_row.addLayout(brand_text, 1)
        description = QLabel(
            "AI-powered thermal satellite image processing for clearer "
            "object interpretation."
        )
        description.setObjectName("homeSubtitle")
        description.setWordWrap(True)

        technology_row = QHBoxLayout()
        technology_row.setSpacing(8)
        for label_text in ("Landsat 8/9", "ESRGAN", "Pix2Pix"):
            chip = QLabel(label_text)
            chip.setObjectName("technologyChip")
            technology_row.addWidget(chip)
        technology_row.addStretch(1)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.home_start_button = QPushButton("Start Processing")
        self.home_start_button.setObjectName("primaryButton")
        self.home_start_button.clicked.connect(self._start_from_home)
        self.home_select_scene_button = QPushButton("Choose Landsat Scene")
        self.home_select_scene_button.setObjectName("secondaryButton")
        self.home_select_scene_button.clicked.connect(self._select_scene)
        actions.addWidget(self.home_start_button)
        actions.addWidget(self.home_select_scene_button)
        actions.addStretch(1)

        self.home_scene_status = QLabel("No scene selected")
        self.home_scene_status.setObjectName("selectedSceneStatus")
        self.home_scene_status.setWordWrap(True)
        intro.addLayout(brand_row)
        intro.addWidget(description)
        intro.addLayout(technology_row)
        intro.addSpacing(4)
        intro.addLayout(actions)
        intro.addWidget(self.home_scene_status)
        intro.addStretch(1)
        workflow_caption = QLabel("FROM SATELLITE DATA TO VISUAL INSIGHT")
        workflow_caption.setObjectName("eyebrow")
        workflow_caption.setWordWrap(True)
        intro.addWidget(workflow_caption)
        workflow = QLabel("01  Prepare bands   /   02  Enhance thermal\n03  Align imagery   /   04  Generate RGB")
        workflow.setObjectName("homeWorkflow")
        workflow.setWordWrap(True)
        intro.addWidget(workflow)

        image_information = QHBoxLayout()
        image_information.setSpacing(12)
        image_information.addWidget(
            self._home_info_card(
                "Thermal Image | ST_B10",
                "Landsat's thermal infrared band is converted from sensor values "
                "to surface temperature in Celsius.",
                (
                    "Source: Landsat 8/9 ST_B10",
                    "Enhanced with ESRGAN before fusion",
                ),
                information=(
                    ("Temperature preparation", "Scaled ST_B10 values are converted to Celsius and saved in a georeferenced thermal raster."),
                    ("Thermal enhancement", "ESRGAN enhances the thermal image in tiles to handle large satellite scenes."),
                    ("Spatial alignment", "The enhanced image is aligned to the reference grid before RGB-thermal fusion."),
                ),
            ),
            1,
        )
        image_information.addWidget(
            self._home_info_card(
                "Colorized RGB",
                "Pix2Pix fuses visible-band context with aligned enhanced thermal "
                "data to create an RGB image.",
                (
                    "Input: B2 + B3 + B4 + thermal",
                    "Output: 3-channel RGB PNG and GeoTIFF",
                ),
                accent=True,
                information=(
                    ("Visible + thermal guidance", "A four-channel Pix2Pix input combines visible bands with the aligned enhanced thermal image."),
                    ("Detail preservation", "Overlapping tiles soften seams; blending with visible RGB helps retain clouds and fine structures."),
                    ("Ready to explore", "View the colorized preview or open the GeoTIFF with its spatial reference in GIS software."),
                ),
            ),
            1,
        )
        hero.addWidget(intro_panel, 5)
        hero.addLayout(image_information, 6)

        features_card = self._create_card("Key features")
        features = QHBoxLayout()
        features.setSpacing(14)
        feature_items = (
            "Scene validation",
            "ESRGAN enhancement",
            "Pix2Pix RGB-thermal fusion",
            "GeoTIFF and PNG export",
        )
        for index, feature in enumerate(feature_items, start=1):
            tile = QFrame()
            tile.setObjectName("featureTile")
            tile_layout = QHBoxLayout(tile)
            tile_layout.setContentsMargins(16, 16, 16, 16)
            tile_layout.setSpacing(12)
            icon_label = QLabel(f"{index:02d}")
            icon_label.setObjectName("homeFeatureNumber")
            icon_label.setFixedSize(40, 40)
            icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label = QLabel(feature)
            label.setObjectName("featureItem")
            label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
            label.setWordWrap(True)
            tile_layout.addWidget(icon_label)
            tile_layout.addWidget(label, 1)
            features.addWidget(tile, 1)
        features_card.layout().addLayout(features)

        footer = QLabel(
            "Infrared Image Colorization and Enhancement  ·  Landsat 8/9"
        )
        footer.setObjectName("footerText")
        layout.addLayout(hero, 3)
        layout.addWidget(features_card)
        layout.addWidget(footer, alignment=Qt.AlignmentFlag.AlignCenter)
        self.home_page = page
        self.tabs.addTab(page, "⌂  Home")

    @staticmethod
    def _home_info_card(
        title: str,
        summary: str,
        details: tuple[str, ...],
        accent: bool = False,
        information: tuple[tuple[str, str], ...] = (),
    ) -> QFrame:
        card = QFrame()
        card.setObjectName("homeImageCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(18, 18, 18, 18)
        card_layout.setSpacing(14)
        heading = QLabel(title)
        heading.setObjectName("homeColorHeading" if accent else "homeThermalHeading")
        heading.setWordWrap(True)
        summary_label = QLabel(summary)
        summary_label.setObjectName("homeInfoSummary")
        summary_label.setWordWrap(True)
        card_layout.addWidget(heading)
        card_layout.addWidget(summary_label)
        for topic, explanation in information:
            information_label = QLabel(
                f"<b>{escape(topic)}</b><br>{escape(explanation)}"
            )
            information_label.setObjectName("homeInfoBody")
            information_label.setWordWrap(True)
            card_layout.addWidget(information_label)
        card_layout.addStretch(1)
        for detail in details:
            detail_label = QLabel(detail)
            detail_label.setObjectName("homeInfoDetail")
            detail_label.setWordWrap(True)
            card_layout.addWidget(detail_label)
        return card

    def _start_from_home(self) -> None:
        self.tabs.setCurrentWidget(self.scene_page)

    def _build_scene_tab(self) -> None:
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 30, 32, 30)
        layout.setSpacing(20)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        scroll.setWidget(content)
        layout.addWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setSpacing(18)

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
        self.scene_path_label.setObjectName("selectedSceneName")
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

        band_card = self._create_card("Band checks and spatial metadata")
        self.band_metadata_card = band_card
        band_card.hide()
        band_grid = QGridLayout()
        band_grid.setHorizontalSpacing(18)
        band_grid.setVerticalSpacing(12)
        for column, text in enumerate(("Required band", "Check", "Dimensions (W x H)", "Coordinate reference system")):
            header = QLabel(text)
            header.setObjectName("sectionTitle")
            header.setWordWrap(True)
            band_grid.addWidget(header, 0, column)
        self.band_metadata_labels: dict[str, tuple[QLabel, QLabel, QLabel]] = {}
        for row, (band, name) in enumerate((
            ("SR_B2", "Blue"), ("SR_B3", "Green"),
            ("SR_B4", "Red"), ("ST_B10", "Thermal"),
        ), start=1):
            band_label = QLabel(f"{band} | {name}")
            band_label.setObjectName("sectionTitle")
            band_label.setWordWrap(True)
            band_grid.addWidget(band_label, row, 0)
            labels = tuple(QLabel(text) for text in ("Not checked", "--", "--"))
            for column, label in enumerate(labels, start=1):
                label.setWordWrap(True)
                label.setTextFormat(Qt.TextFormat.PlainText)
                label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                band_grid.addWidget(label, row, column)
            self.band_metadata_labels[band] = labels
        band_grid.setColumnStretch(2, 1)
        band_grid.setColumnStretch(3, 2)
        band_card.layout().addLayout(band_grid)
        metadata_note = QLabel("Dimensions and CRS are read from raster headers. Hover over a check to see its source file or error.")
        metadata_note.setObjectName("mutedText")
        metadata_note.setWordWrap(True)
        band_card.layout().addWidget(metadata_note)

        layout.addWidget(title)
        layout.addWidget(eyebrow)
        layout.addWidget(description)
        layout.addWidget(scene_card)
        layout.addWidget(band_card)
        layout.addWidget(self.open_output_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addStretch(1)
        self.scene_page = page
        self.tabs.addTab(page, "▣  Scene")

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

        self.cancel_button = QPushButton("Stop processing")
        self.cancel_button.setObjectName("dangerButton")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._confirm_cancel_pipeline)
        status_header = QHBoxLayout()
        status_header.addWidget(self.current_stage_label, 1)
        status_header.addWidget(self.cancel_button)

        status_card = self._create_card("Processing status")
        status_card.layout().addLayout(status_header)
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
        self.processing_page = page
        self.tabs.addTab(page, "▶  Processing")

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
        self.tabs.addTab(page, "≡  Live Output")

    def _build_results_tab(self) -> None:
        page = QWidget()
        page.setObjectName("page")
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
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
        layout.addWidget(results_card)
        layout.addWidget(preview_card)
        layout.addStretch(1)
        scroll_area.setWidget(content)
        page_layout.addWidget(scroll_area)
        self.results_page = page
        self.tabs.addTab(page, "▥  Results")
        self._clear_image(self.thermal_image_label, "Thermal image")
        self._clear_image(
            self.esrgan_comparison_label,
            "ESRGAN before / after comparison",
        )
        self._clear_image(self.pix2pix_image_label, "Pix2Pix Colorized RGB")
        self._clear_image(self.preview_image_label, "Pix2Pix_Preview.png will appear here")

    def _build_summary_tab(self) -> None:
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(26, 24, 26, 24)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout.addWidget(scroll)
        scroll.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setSpacing(18)
        title = QLabel("Run Summary")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        subtitle = QLabel("Your scene, processing details, and generated outputs at a glance.")
        subtitle.setObjectName("mutedText")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        metrics = QGridLayout()
        metrics.setSpacing(16)
        self.summary_metrics: dict[str, QLabel] = {}
        for index, (name, initial) in enumerate((
            ("Scene", "No run yet"),
            ("Duration", "Awaiting run"),
            ("Models Used", "ESRGAN + Pix2Pix\nConfigured pipeline"),
            ("Output Generated", "Awaiting run"),
            ("Resolution", "Awaiting output"),
            ("Status", "Ready to process"),
        )):
            tile = self._create_card(name)
            value = QLabel(initial)
            value.setObjectName("summaryMetric")
            value.setWordWrap(True)
            value.setMinimumHeight(60)
            tile.layout().addWidget(value)
            self.summary_metrics[name] = value
            metrics.addWidget(tile, index // 3, index % 3)
        for column in range(3):
            metrics.setColumnStretch(column, 1)
        layout.addLayout(metrics)
        card = self._create_card("Output files")
        self.summary_status = QLabel("Ready to process")
        self.summary_status.setObjectName("sectionTitle")
        card.layout().addWidget(self.summary_status)
        self.summary_details = QLabel("Run a scene to see its processing time and saved outputs.")
        self.summary_details.setWordWrap(True)
        self.summary_details.setTextFormat(Qt.TextFormat.RichText)
        card.layout().addWidget(self.summary_details)
        folder_card = self._create_card("Output Folder")
        self.summary_folder_label = QLabel("Available after successful processing.")
        self.summary_folder_label.setObjectName("pathLabel")
        self.summary_folder_label.setWordWrap(True)
        self.summary_folder_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        folder_card.layout().addWidget(self.summary_folder_label)
        actions = QHBoxLayout()
        self.summary_open_button = QPushButton("Open output folder")
        self.summary_open_button.setObjectName("primaryButton")
        self.summary_open_button.setEnabled(False)
        self.summary_open_button.clicked.connect(self._open_summary_folder)
        self.summary_results_button = QPushButton("View results")
        self.summary_results_button.setEnabled(False)
        self.summary_results_button.clicked.connect(
            lambda: self.tabs.setCurrentWidget(self.results_page)
        )
        actions.addWidget(self.summary_open_button)
        actions.addWidget(self.summary_results_button)
        actions.addStretch(1)
        folder_card.layout().addLayout(actions)
        layout.addWidget(card)
        layout.addWidget(folder_card)
        layout.addStretch(1)
        self.summary_page = page
        self.tabs.addTab(page, "Summary")

    def _open_summary_folder(self) -> None:
        if self.summary_output_directory is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.summary_output_directory)))

    def _update_summary(self, status: str, completed: bool = False) -> None:
        self.summary_status.setText(status)
        elapsed = (
            max(0, int(monotonic() - self.processing_started_at))
            if self.processing_started_at is not None else 0
        )
        minutes, seconds = divmod(elapsed, 60)
        self.summary_metrics["Scene"].setText(self.scene_directory.name if self.scene_directory else "None")
        self.summary_metrics["Duration"].setText(
            f"{minutes} min {seconds} sec" if minutes else f"{seconds} seconds"
        )
        self.summary_metrics["Status"].setText("Completed" if completed else status)
        self.summary_metrics["Models Used"].setText(
            "ESRGAN + Pix2Pix" if completed else "ESRGAN + Pix2Pix\nConfigured pipeline"
        )
        self.summary_metrics["Output Generated"].setText("Awaiting completion" if status == "Processing in progress" else "Run incomplete")
        self.summary_metrics["Resolution"].setText("Awaiting output" if status == "Processing in progress" else "Unavailable")
        self.summary_folder_label.setText("Available after successful processing.")
        rows = [
            ("Scene", self.scene_directory.name if self.scene_directory else "None"),
            ("Processing time", f"{minutes} min {seconds} sec"),
        ]
        folder = self.summary_output_directory
        if completed and folder is not None:
            self.summary_folder_label.setText(str(folder))
            formats = []
            for extension, name in (("png", "PNG"), ("tif", "GeoTIFF")):
                output = folder / f"Pix2Pix_Colorized_RGB.{extension}"
                if output.is_file() and output.stat().st_size > 0:
                    formats.append(name)
            self.summary_metrics["Output Generated"].setText(" + ".join(formats) or "No RGB outputs found")
            size = QImageReader(str(folder / "Pix2Pix_Colorized_RGB.png")).size()
            if size.isValid():
                self.summary_metrics["Resolution"].setText(f"{size.width()} \u00d7 {size.height()} px")
            for label, filename in (
                ("Enhanced thermal", "Enhanced_Thermal/Enhanced_Thermal_Image.tif"),
                ("RGB image", "Pix2Pix_Colorized_RGB.png"),
                ("RGB GeoTIFF", "Pix2Pix_Colorized_RGB.tif"),
                ("Comparison preview", "Pix2Pix_Preview.png"),
            ):
                path = folder / filename
                saved = path.is_file() and path.stat().st_size > 0
                rows.append((label, "Saved" if saved else "Missing or empty"))
            rows.append(("Output folder", str(folder)))
        elif status != "Processing in progress":
            rows.append(("Outputs", "Run incomplete; partial files may remain. See Live Output for details."))
        self.summary_details.setText(
            "<table cellspacing='12'>" + "".join(
                f"<tr><td><b>{escape(label)}</b></td><td>{escape(value)}</td></tr>"
                for label, value in rows
            ) + "</table>"
        )
        self.summary_open_button.setEnabled(completed and folder is not None and folder.is_dir())
        self.summary_results_button.setEnabled(completed)

    def _build_about_tab(self) -> None:
        page = QWidget()
        page.setObjectName("page")
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(18)

        title = QLabel("About this project")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        intro = QFrame()
        intro.setObjectName("homeIntroPanel")
        intro_layout = QVBoxLayout(intro)
        intro_layout.setContentsMargins(22, 20, 22, 20)
        heading = QLabel("Turning thermal information into visual insight")
        heading.setObjectName("sectionTitle")
        heading.setWordWrap(True)
        intro_layout.addWidget(heading)
        story = QLabel(
            "Thermal imagery reveals temperature patterns, while visible imagery "
            "provides familiar color and texture. This project brings both together "
            "to support clearer interpretation of Landsat scenes through thermal "
            "enhancement and guided RGB generation."
        )
        story.setWordWrap(True)
        intro_layout.addWidget(story)
        layout.addWidget(intro)

        sections = (
            ("Project Objective", "Infrared Image Colorization and Enhancement for Improved Object Interpretation. "
             "Enhance thermal imagery, combine it with visible-band guidance, and produce "
             "a colorized RGB representation while retaining the spatial reference for GIS use."),
            ("Dataset", "Landsat 8/9 scenes use SR_B2 (blue), SR_B3 (green), SR_B4 (red), and ST_B10 "
             "(surface temperature). Each scene is stored separately. Shared training datasets "
             "split complete scenes into training, validation, and test sets to avoid patch leakage. "
             "The Pix2Pix dataset builder requires at least 10 valid scenes by default."),
            ("Methodology", "01  Prepare visible RGB with contrast stretching.\n"
             "02  Convert ST_B10 values to Celsius and prepare the thermal image.\n"
             "03  Enhance thermal imagery with ESRGAN.\n"
             "04  Align the enhanced thermal image to the reference pixel grid.\n"
             "05  Fuse visible RGB and thermal guidance with Pix2Pix, blend overlapping tiles, and export results."),
            ("Models", "ESRGAN enhances thermal imagery using a shared checkpoint and tiled inference. "
             "Pix2Pix uses a four-channel U-Net generator and a conditional PatchGAN discriminator, "
             "trained with adversarial and L1 reconstruction losses. Training runs separately from "
             "desktop processing. Final compositing retains 70% of visible RGB to help preserve detail; "
             "the result is an RGB-thermal fusion visualization."),
            ("Outputs", "Preprocessed Celsius GeoTIFF and thermal PNG; enhanced and aligned thermal GeoTIFFs; "
             "ESRGAN before/after comparison; Pix2Pix colorized RGB PNG and GeoTIFF; and a saved "
             "two-panel preview. The RGB GeoTIFF carries the aligned raster's spatial reference. "
             "The generated RGB image represents visual color, not a Celsius temperature measurement."),
            ("Technology Stack", "Python and PySide6 power the desktop interface. PyTorch runs the models, "
             "with CUDA support when available. Rasterio/GDAL handle geospatial raster processing; "
             "NumPy, OpenCV, Pillow, and Matplotlib support image preparation and visualization. "
             "Windowed processing and tiled inference help manage large scenes."),
            ("Future Scope", "Add PSNR and SSIM evaluation on held-out scenes, compare against a visible "
             "RGB baseline, and measure cloud/detail preservation. Explore LPIPS and FID evaluation, "
             "test more unseen locations and seasons, and package the desktop application for "
             "other Windows computers. Quantitative quality metrics are not implemented yet."),
            ("Developer", "Developer and institution details have not been added yet."),
        )
        grid = QGridLayout()
        grid.setSpacing(16)
        for index, (name, description) in enumerate(sections):
            card = self._create_card(name)
            body = QLabel(description)
            body.setWordWrap(True)
            body.setTextFormat(Qt.TextFormat.PlainText)
            body.setAlignment(Qt.AlignmentFlag.AlignTop)
            card.layout().addWidget(body)
            card.layout().addStretch(1)
            grid.addWidget(card, index // 2, index % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        layout.addStretch(1)
        self.about_page = page
        self.tabs.addTab(page, "About")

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
        scene_name = self.scene_directory.name
        self.scene_path_label.setText(scene_name)
        self.scene_path_label.setToolTip(str(self.scene_directory))
        self.home_scene_status.setText(f"Selected scene: {scene_name}")
        self.validation_label.setText("Scene selected. Validate it before processing.")
        self.validation_label.setStyleSheet("")
        self.scene_validated = False
        self.band_metadata_card.hide()
        self.run_button.setEnabled(False)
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
        import rasterio

        self.band_metadata_card.show()
        errors = []
        rgb_metadata = []
        try:
            files = sorted(path for path in self.scene_directory.rglob("*") if path.is_file())
        except OSError as error:
            files = []
            errors.append(str(error))
        for band, (check, dimensions, crs_label) in self.band_metadata_labels.items():
            dimensions.setText("--")
            crs_label.setText("--")
            crs_label.setToolTip("")
            check.setStyleSheet("color: #C96F4F; font-weight: 600;")
            matches = [path for path in files if path.name.upper().endswith(f"{band}.TIF")
                       and (band == "ST_B10" or path.parent == self.scene_directory)]
            if len(matches) != 1:
                message = "Missing" if not matches else "Multiple matches"
                check.setText(message)
                check.setToolTip("No matching input TIFF found." if not matches else "\n".join(str(p) for p in matches))
                errors.append(f"{band}: {message.lower()}")
                continue
            path = matches[0]
            try:
                with rasterio.open(path) as source:
                    dimensions.setText(f"{source.width} x {source.height} px")
                    crs_label.setText(source.crs.to_string() if source.crs else "Not defined")
                    crs_label.setToolTip(source.crs.to_wkt() if source.crs else "This raster has no CRS metadata.")
                    if source.crs is None:
                        check.setText("CRS missing")
                        errors.append(f"{band}: CRS missing")
                    else:
                        check.setText("Ready")
                        check.setStyleSheet("color: #496044; font-weight: 600;")
                    if band != "ST_B10":
                        rgb_metadata.append((source.width, source.height, source.crs, source.transform))
                check.setToolTip(str(path))
            except (rasterio.errors.RasterioError, OSError, ValueError) as error:
                check.setText("Unreadable")
                check.setToolTip(f"{path}\n{error}")
                errors.append(f"{band}: unreadable raster")
        if len(rgb_metadata) == 3 and any(item != rgb_metadata[0] for item in rgb_metadata[1:]):
            errors.append("Visible bands have different dimensions, CRS, or pixel grids")
        valid = not errors
        self.scene_validated = valid
        self.validation_label.setText(
            "Scene ready: all four bands are readable, with CRS metadata and matching visible-band grids."
            if valid else "Scene needs attention: " + "; ".join(errors)
        )
        self.validation_label.setStyleSheet("color: #496044;" if valid else "color: #C96F4F;")
        self.run_button.setEnabled(valid and self.pipeline_thread is None)
        return valid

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
        self.processing_started_at = monotonic()
        self.summary_output_directory = None
        self._update_summary("Processing in progress")
        self.progress_bar.setValue(0)
        self.current_stage_label.setText("Starting pipeline...")
        self.log_view.clear()
        self.activity_list.clear()
        self.processing_scene_label.setText(
            f"Scene: {self.scene_directory.name}"
        )
        self.processing_output_label.setText(
            f"Output: {self.scene_directory / 'Output'}"
        )
        self.results_status.setText("Processing is running. Results will appear when it completes.")
        self.tabs.setCurrentWidget(self.processing_page)
        self._set_running(True)
        self._add_activity("Pipeline started.")

        self.pipeline_thread = QThread(self)
        self.cancel_event = Event()
        self.pipeline_worker = PipelineWorker(
            self.scene_directory,
            self.cancel_event,
        )
        self.pipeline_worker.moveToThread(self.pipeline_thread)
        self.pipeline_thread.started.connect(self.pipeline_worker.run)
        self.pipeline_worker.stage_changed.connect(self._on_stage_changed)
        self.pipeline_worker.output_received.connect(self._append_log)
        self.pipeline_worker.succeeded.connect(self._on_pipeline_succeeded)
        self.pipeline_worker.failed.connect(self._on_pipeline_failed)
        self.pipeline_worker.cancelled.connect(self._on_pipeline_cancelled)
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
            "pending": ("#96978D", "○"),
            "started": ("#6B7F5B", "●"),
            "completed": ("#2E3A2F", "✓"),
            "failed": ("#C96F4F", "✕"),
            "cancelled": ("#C96F4F", "■"),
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
        elif status == "cancelled":
            self.current_stage_label.setText(f"Stopped during: {stage_name}")
            self._add_activity(f"Stopped: {stage_name}")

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
        if self.cancel_event is not None and self.cancel_event.is_set():
            self._on_pipeline_cancelled()
            return
        self.output_directory = Path(output_directory)
        self.summary_output_directory = self.output_directory
        self._update_summary("Processing complete", completed=True)
        self.current_stage_label.setText("Pipeline completed successfully.")
        self.progress_bar.setValue(len(STAGES))
        self.results_status.setText(f"Outputs saved to: {self.output_directory}")
        self._add_activity("All processing stages completed successfully.")
        self._load_results()
        self.tabs.setCurrentWidget(self.summary_page)

    @Slot(str)
    def _on_pipeline_failed(self, error_message: str) -> None:
        self._update_summary("Processing failed")
        self.current_stage_label.setText("Pipeline failed.")
        self.results_status.setText(
            "Processing did not finish. Review the error and live output."
        )
        self._add_activity("Pipeline failed. Check Live Output for details.")
        QMessageBox.critical(
            self,
            "Processing failed",
            f"{error_message}\n\nCheck Live Output for details and "
            "confirm that the required model checkpoints are available.",
        )
        self.tabs.setCurrentWidget(self.processing_page)

    @Slot()
    def _on_pipeline_cancelled(self) -> None:
        self._update_summary("Processing stopped")
        self.cancel_button.setEnabled(False)
        for stage_name, status in self.stage_states.items():
            if status == "started":
                self.stage_states[stage_name] = "cancelled"
        self._render_stage_rows()
        self.current_stage_label.setText("Processing stopped.")
        self.stage_description_label.setText(
            "The current stage was stopped. Partial output files may remain."
        )
        self.stage_progress_bar.setRange(0, 1)
        self.stage_progress_bar.setValue(0)
        self.stage_progress_bar.setFormat("Stopped")
        self.results_status.setText(
            "Processing was stopped before completion; results may be incomplete."
        )
        self._add_activity("Processing stopped by user.")

    @Slot()
    def _on_thread_finished(self) -> None:
        self._set_running(False)
        self.pipeline_worker = None
        self.pipeline_thread = None
        self.cancel_event = None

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
        self.home_select_scene_button.setEnabled(not running)
        self.home_start_button.setEnabled(not running)
        self.validate_button.setEnabled(not running)
        self.run_button.setEnabled(not running and self.scene_directory is not None and self.scene_validated)
        self.cancel_button.setEnabled(running)
        self.cancel_button.setText("Stop processing")

    def _confirm_cancel_pipeline(self) -> None:
        if self.cancel_event is None or self.pipeline_thread is None:
            return
        if not self.pipeline_thread.isRunning() or self.cancel_event.is_set():
            return
        answer = QMessageBox.question(
            self,
            "Stop processing?",
            "This will immediately stop the active stage and the remaining "
            "pipeline. Partial output files may remain and results may be "
            "incomplete. Do you want to stop processing?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.cancel_button.setEnabled(False)
        self.cancel_button.setText("Stopping...")
        self.current_stage_label.setText("Stopping processing...")
        self.stage_description_label.setText(
            "Terminating the active process and its child processes."
        )
        self._add_activity("Cancellation confirmed; stopping active processing.")
        self.cancel_event.set()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.pipeline_thread is not None and self.pipeline_thread.isRunning():
            QMessageBox.information(
                self,
                "Processing in progress",
                "Wait for processing to stop, or use the Stop processing button "
                "to terminate the active pipeline.",
            )
            event.ignore()
            return
        event.accept()


def apply_theme(application: QApplication) -> None:
    """Apply the app's light theme independently of window creation."""
    application.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#F8F6EE"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#2E3A2F"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#FFFEFA"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#F2EEE3"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#2E3A2F"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#F8F6EE"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#2E3A2F"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#6B7F5B"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    application.setPalette(palette)
    application.setStyleSheet(
        """
        QWidget {
            color: #2E3A2F;
            font-family: "Segoe UI";
            font-size: 10pt;
        }
        QMainWindow { background: #F8F6EE; }
        QWidget#page { background: #F8F6EE; }
        QTabWidget::pane {
            background: #F8F6EE;
            border: none;
        }
        QScrollArea { background: #F8F6EE; border: none; }
        QTabBar {
            background: #FFFEFA;
            border-bottom: 1px solid #D9C9B2;
        }
        QTabBar::tab {
            color: #2E3A2F;
            background: #FFFEFA;
            border: none;
            border-radius: 8px;
            padding: 12px 12px;
            margin: 7px 4px 6px 4px;
        }
        QTabBar::tab:hover { color: #2E3A2F; background: #F2EEE3; }
        QTabBar::tab:selected {
            color: #FFFFFF;
            background: #2E3A2F;
            font-weight: 700;
        }
        QLabel { background: transparent; }
        QLabel#pageTitle {
            font-size: 22pt;
            font-weight: 700;
            color: #2E3A2F;
        }
        QLabel#summaryMetric {
            color: #36513C;
            font-size: 17pt;
            font-weight: 650;
            padding: 8px 0;
        }
        QLabel#homeTitle {
            font-size: 23pt;
            font-weight: 750;
            color: #2E3A2F;
        }
        QLabel#projectLogo { background: transparent; }
        QFrame#homeIntroPanel {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                stop:0 #E8EEDF, stop:1 #F2F1E7);
            border: 1px solid #D5DFCA;
            border-radius: 18px;
        }
        QLabel#homeWorkflow {
            color: #52634B;
            font-size: 10pt;
            padding: 10px 0;
        }
        QLabel#homeFeatureNumber {
            color: #496044;
            background: #E4EBD9;
            border-radius: 12px;
            font-size: 12pt;
            font-weight: 700;
        }
        QLabel#homeThermalHeading, QLabel#homeColorHeading {
            border-radius: 9px;
            padding: 10px 12px;
            font-size: 11pt;
            font-weight: 700;
        }
        QLabel#homeThermalHeading { color: #36513C; background: #E8EEDF; }
        QLabel#homeColorHeading { color: #9A4F35; background: #F6E6DC; }
        QLabel#homeSubtitle {
            color: #667064;
            font-size: 13pt;
        }
        QLabel#eyebrow {
            color: #6B7F5B;
            font-size: 9pt;
            font-weight: 700;
            letter-spacing: 1px;
        }
        QLabel#mutedText { color: #687064; }
        QLabel#cardTitle {
            color: #2E3A2F;
            background: #FFFEFA;
            font-size: 12pt;
            font-weight: 700;
        }
        QLabel#sectionTitle {
            color: #2E3A2F;
            font-size: 11pt;
            font-weight: 650;
        }
        QLabel#statusLabel {
            color: #6B7F5B;
            padding: 4px 2px;
        }
        QLabel#pathLabel {
            color: #2E3A2F;
            background: #F8F6EE;
            border: 1px solid #D9C9B2;
            border-radius: 6px;
            padding: 8px 12px;
        }
        QLabel#selectedSceneStatus, QLabel#selectedSceneName {
            color: #2E3A2F;
            background: #E8ECDD;
            border: 1px solid #6B7F5B;
            border-radius: 8px;
            padding: 9px 12px;
            font-size: 12pt;
            font-weight: 700;
        }
        QLabel#workflowText {
            color: #2E3A2F;
            background: #F2EEE3;
            border: 1px solid #D9C9B2;
            border-radius: 6px;
            padding: 14px;
            font-weight: 600;
        }
        QFrame#card, QFrame#imageCard {
            background: #FFFEFA;
            border: 1px solid #D9C9B2;
            border-radius: 10px;
        }
        QFrame#homeImageCard {
            background: #FFFEFA;
            border: 1px solid #D9C9B2;
            border-radius: 16px;
        }
        QFrame#featureTile {
            background: #F2EEE3;
            border: 1px solid #E8DFD0;
            border-radius: 8px;
        }
        QFrame#card QLabel#cardTitle { border: none; }
        QLabel#technologyChip {
            color: #2E3A2F;
            background: #E8ECDD;
            border: 1px solid #D4DDC9;
            border-radius: 13px;
            padding: 6px 12px;
            font-weight: 650;
        }
        QLabel#accentTag {
            color: #FFFFFF;
            background: #C96F4F;
            border-radius: 10px;
            padding: 5px 10px;
            font-weight: 700;
        }
        QLabel#homeInfoSummary {
            color: #687064;
            font-size: 11pt;
        }
        QLabel#homeInfoBody {
            color: #43533E;
            font-size: 10pt;
            background: #F7F5EE;
            border-radius: 7px;
            padding: 8px 10px;
        }
        QLabel#homeInfoDetail {
            color: #43533E;
            background: #F2EEE3;
            border: 1px solid #E8DFD0;
            border-radius: 7px;
            padding: 8px 10px;
            font-weight: 650;
        }
        QLabel#workflowStep {
            color: #2E3A2F;
            background: #F2EEE3;
            border: 1px solid #E8DFD0;
            border-radius: 8px;
            padding: 8px;
            font-weight: 650;
        }
        QLabel#workflowArrow { color: #6B7F5B; font-size: 16pt; font-weight: 700; }
        QLabel#featureItem {
            color: #43533E;
            font-size: 11pt;
            font-weight: 600;
        }
        QLabel#featureIcon { background: transparent; }
        QLabel#footerText { color: #7A7A6F; font-size: 9pt; }
        QLabel#resultImage, QLabel#previewImage {
            color: #6B7F5B;
            background: #FFFEFA;
            border: 1px solid #D9C9B2;
            border-radius: 6px;
            padding: 6px;
        }
        QPushButton {
            color: #2E3A2F;
            min-height: 40px;
            padding: 5px 16px;
            border-radius: 8px;
            background: #FFFEFA;
            border: 1px solid #D9C9B2;
        }
        QPushButton:hover {
            color: #2E3A2F;
            background: #F2EEE3;
            border-color: #6B7F5B;
        }
        QPushButton:pressed { background: #E8ECDD; }
        QPushButton:disabled {
            color: #96978D;
            background: #EEECE4;
            border-color: #E4DFD4;
        }
        QPushButton#primaryButton {
            color: #FFFFFF;
            background: #2E3A2F;
            border: none;
            font-weight: 700;
        }
        QPushButton#primaryButton:hover { background: #43533E; }
        QPushButton#primaryButton:pressed { background: #202A21; }
        QPushButton#dangerButton {
            color: #FFFFFF;
            background: #C96F4F;
            border: none;
            font-weight: 700;
        }
        QPushButton#dangerButton:hover { background: #B95F42; }
        QPushButton#dangerButton:pressed { background: #A94F35; }
        QPushButton#linkButton {
            color: #6B7F5B;
            background: transparent;
            border: none;
            font-weight: 600;
        }
        QPushButton#linkButton:hover {
            color: #2E3A2F;
            background: #E8ECDD;
        }
        QPushButton#accentButton {
            color: #FFFFFF;
            background: #C96F4F;
            border: none;
            font-weight: 700;
        }
        QProgressBar {
            color: #2E3A2F;
            min-height: 20px;
            text-align: center;
            border: 1px solid #D9C9B2;
            border-radius: 6px;
            background: #F8F6EE;
        }
        QProgressBar::chunk {
            background: #6B7F5B;
            border-radius: 5px;
        }
        QTextEdit {
            color: #2E3A2F;
            background: #FFFEFA;
            border: 1px solid #D9C9B2;
            border-radius: 6px;
            padding: 8px;
            selection-background-color: #D9C9B2;
        }
        QListWidget {
            color: #43533E;
            background: #FFFEFA;
            border: 1px solid #D9C9B2;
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
