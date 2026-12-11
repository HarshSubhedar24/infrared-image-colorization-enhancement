"""PySide6 desktop interface for Landsat scene processing."""

from __future__ import annotations

from datetime import datetime
from html import escape
import re
import sys
from threading import Event
from time import monotonic
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, QSize, QThread, QUrl, Qt, Signal, Slot
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QDesktopServices,
    QIcon,
    QPalette,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QGridLayout,
    QLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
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
from scene_coordinates import read_scene_coordinates
from image_viewer import ImageViewer


PROJECT_TITLE = "Landsat Imaging Lab"
PROJECT_LOGO_PATHS = {
    "dark": Path(__file__).resolve().parent / "assets" / "infrared_logo_dark_v2.png",
    "light": Path(__file__).resolve().parent / "assets" / "infrared_logo_light_v2.png",
}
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
        # Let the layout size the viewport; scaled pixmaps must not resize it.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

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
                self.contentsRect().size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class HeroImage(ImagePreview):
    """Fill the Home image area without distorting the scene."""

    def _update_scaled_image(self) -> None:
        if self._source_pixmap is None:
            return
        scaled = self._source_pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled.copy(
            max(0, (scaled.width() - self.width()) // 2),
            max(0, (scaled.height() - self.height()) // 2),
            self.width(), self.height(),
        ))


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
        self.theme_logos = {}
        for theme, path in PROJECT_LOGO_PATHS.items():
            pixmap = QPixmap(str(path))
            if pixmap.isNull():
                raise FileNotFoundError(f"Unable to load project logo: {path}")
            self.theme_logos[theme] = pixmap
        dark = QApplication.instance().property("darkMode") is not False
        self.project_logo = self.theme_logos["dark" if dark else "light"]

        self.setWindowTitle(PROJECT_TITLE)
        self.setWindowIcon(QIcon(self.project_logo))
        self.resize(1160, 790)
        self.setMinimumSize(1000, 680)

        self.tabs = QTabWidget()
        self.tabs.tabBar().hide()
        self.navigation_bar = QTabBar()
        self.navigation_bar.setExpanding(True)
        self.navigation_bar.setDrawBase(False)
        self.theme_toggle = QPushButton()
        self.theme_toggle.setObjectName("themeToggle")
        self.theme_toggle.setCheckable(True)
        self.theme_toggle.setFixedSize(40, 40)
        self.theme_toggle.setIconSize(QSize(24, 24))
        self.theme_toggle.setAccessibleName("Switch between light and dark themes")
        self.header_controls = QFrame()
        self.header_controls.setObjectName("headerControls")
        header_layout = QHBoxLayout(self.header_controls)
        header_layout.setContentsMargins(0, 0, 10, 0)
        header_layout.setSpacing(0)
        header_layout.addWidget(self.navigation_bar, 1)
        header_layout.addWidget(self.theme_toggle, 0, Qt.AlignmentFlag.AlignVCenter)
        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.header_controls)
        central_layout.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        self._build_home_tab()
        self._build_scene_tab()
        self._build_processing_tab()
        self._build_live_output_tab()
        self._build_summary_tab()
        self._build_results_tab()
        self._build_about_tab()
        for index in range(self.tabs.count()):
            self.navigation_bar.addTab(self.tabs.tabText(index))
        self.navigation_bar.currentChanged.connect(self.tabs.setCurrentIndex)
        self.tabs.currentChanged.connect(self.navigation_bar.setCurrentIndex)
        self._set_running(False)
        app = QApplication.instance()
        self.theme_toggle.setChecked(app.property("darkMode") is False)
        self._update_theme_toggle(self.theme_toggle.isChecked())
        self.theme_toggle.toggled.connect(self._toggle_theme)

    def _toggle_theme(self, light_mode: bool) -> None:
        apply_theme(QApplication.instance(), dark=not light_mode)
        self._update_project_logo(light_mode)
        self._update_theme_toggle(light_mode)
        # Refresh inline status colors and HTML without resetting run state.
        for label in (self.validation_label, *(labels[0] for labels in self.band_metadata_labels.values())):
            style = label.styleSheet()
            for old in ("#86EFAC", "#167347"):
                style = style.replace(old, self._status_color(True))
            for old in ("#FDA4AF", "#B4233B"):
                style = style.replace(old, self._status_color(False))
            label.setStyleSheet(style)
        self._render_stage_rows()

    def _update_project_logo(self, light_mode: bool) -> None:
        self.project_logo = self.theme_logos["light" if light_mode else "dark"]
        self.home_logo_label.setPixmap(self.project_logo.scaled(
            44, 44, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))
        self.setWindowIcon(QIcon(self.project_logo))

    def _update_theme_toggle(self, light_mode: bool) -> None:
        # Painted icons share an exact center, independent of font baselines.
        pixmap = QPixmap(48, 48)
        pixmap.setDevicePixelRatio(2)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor("#142D4E" if light_mode else "#E8EEF7")
        painter.setPen(QPen(color, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if light_mode:
            moon = QPainterPath()
            moon.addEllipse(QRectF(3, 3, 18, 18))
            cutout = QPainterPath()
            cutout.addEllipse(QRectF(9, 0, 16, 16))
            painter.fillPath(moon.subtracted(cutout), color)
        else:
            painter.drawEllipse(QPointF(12, 12), 4, 4)
            for x1, y1, x2, y2 in (
                (12, 2, 12, 5), (12, 19, 12, 22),
                (2, 12, 5, 12), (19, 12, 22, 12),
                (5, 5, 7, 7), (17, 17, 19, 19),
                (5, 19, 7, 17), (17, 7, 19, 5),
            ):
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        painter.end()
        self.theme_toggle.setIcon(QIcon(pixmap))
        self.theme_toggle.setFixedSize(40, 40)
        action = "Switch to dark mode" if light_mode else "Switch to light mode"
        self.theme_toggle.setToolTip(action)
        self.theme_toggle.setAccessibleName(action)

    @staticmethod
    def _status_color(success: bool) -> str:
        dark = QApplication.instance().property("darkMode") is not False
        return ("#86EFAC" if dark else "#167347") if success else ("#FDA4AF" if dark else "#B4233B")

    def _build_home_tab(self) -> None:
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
        layout.setContentsMargins(40, 32, 40, 28)
        layout.setSpacing(32)

        hero = QHBoxLayout()
        hero.setSpacing(40)
        intro = QVBoxLayout()
        intro.setSpacing(18)
        brand = QHBoxLayout()
        brand.setSpacing(12)
        self.home_logo_label = QLabel()
        self.home_logo_label.setObjectName("projectLogo")
        self.home_logo_label.setFixedSize(48, 48)
        self.home_logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.home_logo_label.setPixmap(self.project_logo.scaled(
            44, 44, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))
        brand.addWidget(self.home_logo_label)
        brand_name = QLabel("LANDSAT IMAGING LAB")
        brand_name.setObjectName("brandName")
        brand.addWidget(brand_name)
        brand.addStretch(1)
        intro.addLayout(brand)
        intro.addSpacing(12)
        title = QLabel("Infrared image colorization\nand enhancement")
        title.setObjectName("homeTitle")
        title.setWordWrap(True)
        intro.addWidget(title)
        description = QLabel(
            "Bring thermal patterns and visible detail together. Enhance "
            "Landsat imagery with ESRGAN, then create guided RGB visualizations "
            "with Pix2Pix."
        )
        description.setObjectName("homeSubtitle")
        description.setWordWrap(True)
        intro.addWidget(description)
        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.home_start_button = QPushButton("Start processing")
        self.home_start_button.setObjectName("primaryButton")
        self.home_start_button.clicked.connect(self._start_from_home)
        self.home_select_scene_button = QPushButton("Choose scene")
        self.home_select_scene_button.setObjectName("secondaryButton")
        self.home_select_scene_button.clicked.connect(self._select_scene)
        actions.addWidget(self.home_start_button)
        actions.addWidget(self.home_select_scene_button)
        actions.addStretch(1)
        intro.addLayout(actions)
        self.home_scene_status = QLabel("Choose a scene, validate its bands, then run processing.")
        self.home_scene_status.setObjectName("mutedText")
        self.home_scene_status.setWordWrap(True)
        intro.addWidget(self.home_scene_status)
        intro.addStretch(1)
        hero.addLayout(intro, 5)

        visual = QVBoxLayout()
        visual.setSpacing(10)
        self.home_hero_image = HeroImage()
        self.home_hero_image.setObjectName("heroImage")
        self.home_hero_image.setMinimumSize(300, 360)
        self.home_hero_image.set_image(
            Path(__file__).resolve().parent / "assets" / "home_satellite.jpg",
            "Earth observation image",
        )
        self.home_hero_image.setToolTip("")
        visual.addWidget(self.home_hero_image, 1)
        hero.addLayout(visual, 6)
        layout.addLayout(hero, 3)

        divider = QFrame()
        divider.setObjectName("sectionDivider")
        divider.setFixedHeight(1)
        layout.addWidget(divider)
        overview = QHBoxLayout()
        overview.setSpacing(32)
        for heading, text in (
            ("Prepare with confidence", "Validate B2, B3, B4, and ST_B10. Review image dimensions and CRS before processing."),
            ("Enhance and combine", "ESRGAN enhances thermal detail. Aligned thermal and visible RGB guide Pix2Pix fusion."),
            ("Explore your results", "Review comparisons and the run summary. Export PNG previews and spatially referenced GeoTIFFs."),
        ):
            section = QVBoxLayout()
            section.setSpacing(10)
            label = QLabel(heading)
            label.setObjectName("sectionTitle")
            label.setWordWrap(True)
            section.addWidget(label)
            body = QLabel(text)
            body.setObjectName("mutedText")
            body.setWordWrap(True)
            section.addWidget(body)
            section.addStretch(1)
            overview.addLayout(section, 1)
        layout.addLayout(overview)
        footer = QLabel("Landsat 8/9 imagery. ESRGAN enhancement. Pix2Pix fusion.")
        footer.setObjectName("footerText")
        footer.setWordWrap(True)
        layout.addWidget(footer)
        self.home_page = page
        self.tabs.addTab(page, "Home")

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

        title = QLabel("Select a Landsat scene")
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
        self.scene_path_label.setMinimumHeight(36)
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

        scene_card = self._create_card("Scene input")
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
        layout.addWidget(description)
        layout.addWidget(scene_card)
        layout.addWidget(band_card)
        layout.addWidget(self.open_output_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addStretch(1)
        self.scene_page = page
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
        activity_card.layout().setAlignment(Qt.AlignmentFlag.AlignTop)
        activity_card.layout().addWidget(self.activity_list)

        layout.addWidget(status_card)
        layout.addWidget(activity_card, 1)
        self.processing_page = page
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
        self.scene_coordinates_label = QLabel("Select a scene to view its geographic coordinates.")
        self.scene_coordinates_label.setObjectName("mutedText")
        self.scene_coordinates_label.setWordWrap(True)
        self.scene_coordinates_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.scene_coordinates_label.setTextFormat(Qt.TextFormat.RichText)
        results_card.layout().addWidget(self.scene_coordinates_label)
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
        self.tabs.addTab(page, "Results")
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
            ("Output Generated", "Awaiting run"),
        )):
            tile = self._create_card(name)
            value = QLabel(initial)
            value.setObjectName("summaryMetric")
            value.setWordWrap(True)
            value.setMinimumHeight(40)
            tile.layout().addWidget(value)
            self.summary_metrics[name] = value
            metrics.addWidget(tile, 0, index)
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
        self.summary_metrics["Output Generated"].setText("Awaiting completion" if status == "Processing in progress" else "Run incomplete")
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
            for label, filename in (
                ("Enhanced thermal", "Enhanced_Thermal/Enhanced_Thermal_Image.tif"),
                ("RGB image", "Pix2Pix_Colorized_RGB.png"),
                ("RGB GeoTIFF", "Pix2Pix_Colorized_RGB.tif"),
                ("Comparison preview", "Pix2Pix_Preview.png"),
            ):
                path = folder / filename
                saved = path.is_file() and path.stat().st_size > 0
                rows.append((label, "Saved" if saved else "Missing or empty"))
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
        intro.setObjectName("aboutIntro")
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
            card.setObjectName("aboutSection")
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
        layout.setSpacing(12)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        title_label = QLabel(title)
        title_label.setObjectName("sectionTitle")
        title_label.setWordWrap(True)
        title_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        image_label = ImagePreview()
        image_label.setObjectName("resultImage")
        image_label.setMinimumSize(240, 200)
        image_label.setMaximumHeight(260)
        image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        open_button = QPushButton(button_text)
        open_button.setObjectName("secondaryButton")
        open_button.setEnabled(False)
        open_button.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        open_button.clicked.connect(
            lambda checked=False, relative_path=output_path, preview=image_label, caption=title: self._open_result_image(
                relative_path, preview, caption
            )
        )
        layout.addWidget(title_label)
        layout.addWidget(image_label, 1)
        layout.addWidget(open_button)
        parent_layout.addWidget(panel, 1)
        return image_label, open_button

    @staticmethod
    def _create_card(title: str) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(22, 20, 22, 20)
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
        self._load_scene_coordinates(self.scene_directory)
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
            check.setStyleSheet(f"color: {self._status_color(False)}; font-weight: 600;")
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
                        check.setStyleSheet(f"color: {self._status_color(True)}; font-weight: 600;")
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
        self.validation_label.setStyleSheet(f"color: {self._status_color(valid)};")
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
        dark = QApplication.instance().property("darkMode") is not False
        styles = {
            "pending": ("#A7B8CE" if dark else "#52677F", "○"),
            "started": ("#2DD4BF" if dark else "#087F75", "●"),
            "completed": (self._status_color(True), "✓"),
            "failed": (self._status_color(False), "✕"),
            "cancelled": (self._status_color(False), "■"),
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

    def _load_scene_coordinates(self, scene_directory: Path) -> None:
        try:
            data = read_scene_coordinates(scene_directory)
        except (OSError, ValueError) as error:
            self.scene_coordinates_label.setText("Scene coordinates unavailable: " + escape(str(error)))
            return
        lines = [f"<b>Scene coordinates / {escape(data['datum'])}</b>"]
        capture_date = data.get("capture_date")
        lines.append("Capture date: " + (
            datetime.fromisoformat(capture_date).strftime("%d %B %Y")
            if capture_date else "Unavailable in scene metadata"
        ))
        latitude, longitude = data["center"]
        lines.append(f"Coordinates of scene: {abs(latitude):.5f}&deg; {'N' if latitude >= 0 else 'S'}, "
                     f"{abs(longitude):.5f}&deg; {'E' if longitude >= 0 else 'W'}")
        if data["warnings"]:
            lines.append("Some metadata files could not be read; coordinates use the valid source.")
        self.scene_coordinates_label.setText("<br>".join(lines))

    def _load_results(self) -> None:
        if self.output_directory is None:
            return
        self._load_scene_coordinates(self.output_directory.parent)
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

    def _open_result_image(self, filename: str, preview: ImagePreview, title: str) -> None:
        if self.output_directory is None:
            return
        path = self.output_directory / filename
        if not path.is_file():
            QMessageBox.warning(self, "Output unavailable", f"File not found:\n{path}")
            return
        # Reuse the full-resolution preview source without decoding it again.
        pixmap = preview._source_pixmap
        if pixmap is None:
            pixmap = QPixmap(str(path))
        try:
            viewer = ImageViewer(pixmap, title, self)
        except ValueError as error:
            QMessageBox.warning(self, "Image unavailable", str(error))
            return
        viewer.show()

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


def apply_theme(application: QApplication, dark: bool = True) -> None:
    """Apply coordinated navy/teal themes without rebuilding any widgets."""
    application.setProperty("darkMode", dark)
    light_colors = {
        "#101722": "#F4F8FA", "#1B2636": "#FFFFFF",
        "#223246": "#EAF2F7", "#E8EEF7": "#142D4E",
        "#35465C": "#CADAE5", "#19363D": "#DCF3F0",
        "#182837": "#EDF7FA", "#2B5157": "#B8DFDC",
        "#B2C4D8": "#415D78", "#99F6E4": "#096B63",
        "#21494C": "#C9EDE7", "#203D49": "#DDF0F6",
        "#B2C0D3": "#52677F", "#21434A": "#DCF3F0",
        "#386068": "#B8DFDC", "#CDDAEB": "#284C70",
        "#202F41": "#EFF5F8", "#A7B8CE": "#52677F",
        "#8EA0B8": "#64748B", "#243143": "#E9EFF4",
        "#344256": "#CADAE5", "#52647B": "#94AABB",
        "#175E59": "#A6E4D9",
    }

    def theme_color(color: str) -> str:
        return color if dark else light_colors.get(color, color)

    application.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(theme_color("#101722")))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(theme_color("#E8EEF7")))
    palette.setColor(QPalette.ColorRole.Base, QColor(theme_color("#1B2636")))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(theme_color("#223246")))
    palette.setColor(QPalette.ColorRole.Text, QColor(theme_color("#E8EEF7")))
    palette.setColor(QPalette.ColorRole.Button, QColor(theme_color("#101722")))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(theme_color("#E8EEF7")))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(theme_color("#2DD4BF")))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#101722"))
    application.setPalette(palette)
    stylesheet = """
        QWidget {
            color: #E8EEF7;
            font-family: "Segoe UI";
            font-size: 10pt;
        }
        QMainWindow { background: #101722; }
        QWidget#page { background: #101722; }
        QTabWidget::pane {
            background: #101722;
            border: none;
        }
        QScrollArea { background: #101722; border: none; }
        QTabBar, QFrame#headerControls {
            background: #1B2636;
            border-bottom: 1px solid #35465C;
        }
        QTabBar::tab {
            color: #E8EEF7;
            background: #1B2636;
            border: none;
            border-radius: 8px;
            padding: 9px 14px;
            margin: 7px 4px 6px 4px;
        }
        QTabBar::tab:hover { color: #E8EEF7; background: #223246; }
        QTabBar::tab:selected {
            color: #101722;
            background: #2DD4BF;
            font-weight: 600;
        }
        QLabel { background: transparent; }
        QFrame#aboutIntro, QFrame#aboutSection {
            background: transparent;
            border: none;
        }
        QFrame#aboutSection QLabel#cardTitle { background: transparent; }
        QFrame#sectionDivider { background: #35465C; border: none; }
        QLabel#heroImage { background: #090D13; border: none; padding: 0; }

        QLabel#pageTitle {
            font-size: 24pt;
            font-weight: 600;
            color: #E8EEF7;
        }
        QLabel#summaryMetric {
            color: #E8EEF7;
            font-size: 12pt;
            font-weight: 600;
            padding: 8px 0;
        }
        QLabel#homeTitle {
            font-size: 24pt;
            font-weight: 600;
            color: #E8EEF7;
        }
        QLabel#projectLogo { background: transparent; }
        QFrame#homeIntroPanel {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                stop:0 #19363D, stop:1 #182837);
            border: 1px solid #2B5157;
            border-radius: 8px;
        }
        QLabel#homeSubtitle {
            color: #B2C0D3;
            font-size: 12pt;
        }
        QLabel#brandName {
            color: #2DD4BF;
            font-family: "Candara";
            font-size: 12pt;
            font-weight: 700;
        }
        QLabel#eyebrow {
            color: #2DD4BF;
            font-size: 10pt;
            font-weight: 600;
            letter-spacing: 0px;
        }
        QLabel#mutedText { color: #B2C0D3; }
        QLabel#cardTitle {
            color: #E8EEF7;
            background: #1B2636;
            font-size: 12pt;
            font-weight: 600;
        }
        QLabel#sectionTitle {
            color: #E8EEF7;
            font-size: 10pt;
            font-weight: 600;
        }
        QLabel#statusLabel {
            color: #2DD4BF;
            padding: 4px 2px;
        }
        QLabel#pathLabel {
            color: #E8EEF7;
            background: #101722;
            border: 1px solid #35465C;
            border-radius: 6px;
            padding: 8px 12px;
        }
        QLabel#selectedSceneStatus, QLabel#selectedSceneName {
            color: #E8EEF7;
            background: #21434A;
            border: 1px solid #2DD4BF;
            border-radius: 8px;
            padding: 9px 12px;
            font-size: 12pt;
            font-weight: 600;
        }
        QLabel#workflowText {
            color: #E8EEF7;
            background: #223246;
            border: 1px solid #35465C;
            border-radius: 6px;
            padding: 14px;
            font-weight: 600;
        }
        QFrame#card, QFrame#imageCard {
            background: #1B2636;
            border: 1px solid #35465C;
            border-radius: 10px;
        }
        QFrame#card QLabel#cardTitle { border: none; }
        QLabel#workflowStep {
            color: #E8EEF7;
            background: #223246;
            border: 1px solid #35465C;
            border-radius: 8px;
            padding: 8px;
            font-weight: 600;
        }
        QLabel#workflowArrow { color: #2DD4BF; font-size: 12pt; font-weight: 600; }
        QLabel#footerText { color: #A7B8CE; font-size: 10pt; }
        QLabel#resultImage, QLabel#previewImage {
            color: #B2C0D3;
            background: #090D13;
            border: 1px solid #35465C;
            border-radius: 6px;
            padding: 6px;
        }
        QPushButton {
            color: #E8EEF7;
            min-height: 28px;
            padding: 4px 14px;
            border-radius: 8px;
            background: #1B2636;
            border: 1px solid #35465C;
        }
        QPushButton:hover {
            color: #E8EEF7;
            background: #223246;
            border-color: #2DD4BF;
        }
        QPushButton:pressed { background: #21434A; }
        QPushButton:disabled {
            color: #8EA0B8;
            background: #243143;
            border-color: #344256;
        }
        QPushButton#primaryButton {
            color: #101722;
            background: #2DD4BF;
            border: none;
            font-weight: 600;
        }
        QPushButton#primaryButton:hover { background: #5EEAD4; }
        QPushButton#primaryButton:pressed { background: #14B8A6; }
        QPushButton#dangerButton {
            color: #FFFFFF;
            background: #A82C42;
            border: none;
            font-weight: 600;
        }
        QPushButton#dangerButton:hover { background: #BE354B; }
        QPushButton#dangerButton:pressed { background: #A32D41; }
        QPushButton#linkButton {
            color: #2DD4BF;
            background: transparent;
            border: none;
            font-weight: 600;
        }
        QPushButton#linkButton:hover {
            color: #E8EEF7;
            background: #21434A;
        }
        QPushButton#accentButton {
            color: #101722;
            background: #2DD4BF;
            border: none;
            font-weight: 600;
        }
        QPushButton#primaryButton:disabled, QPushButton#dangerButton:disabled,
        QPushButton#accentButton:disabled, QPushButton#linkButton:disabled {
            color: #8EA0B8;
            background: #243143;
            border: 1px solid #344256;
        }
        QPushButton#themeToggle {
            color: #E8EEF7;
            background: transparent;
            border: 1px solid transparent;
            min-height: 0;
            min-width: 0;
            padding: 0;
            margin: 0;
        }
        QPushButton#themeToggle:hover {
            color: #99F6E4;
            background: #223246;
        }
        QPushButton#themeToggle:pressed { background: #21434A; }
        QPushButton#themeToggle:focus-visible { border: 1px solid #2DD4BF; }
        QPushButton:focus { border: 2px solid #5EEAD4; }
        QToolTip {
            color: #E8EEF7;
            background: #223246;
            border: 1px solid #52647B;
            padding: 6px;
        }
        QProgressBar {
            color: #E8EEF7;
            min-height: 20px;
            text-align: center;
            border: 1px solid #35465C;
            border-radius: 6px;
            background: #101722;
        }
        QProgressBar::chunk {
            background: #175E59;
            border-radius: 5px;
        }
        QTextEdit {
            color: #E8EEF7;
            background: #1B2636;
            border: 1px solid #35465C;
            border-radius: 6px;
            padding: 8px;
            selection-background-color: #2DD4BF;
            selection-color: #101722;
        }
        QListWidget {
            color: #CDDAEB;
            background: #1B2636;
            border: 1px solid #35465C;
            border-radius: 6px;
            padding: 6px;
        }
        QListWidget::item { padding: 5px 4px; }
        """
    if not dark:
        stylesheet = re.sub(r"#[0-9A-Fa-f]{6}", lambda match: theme_color(match.group()), stylesheet)
        # Teal actions and text selections keep navy text in either mode.
        stylesheet = stylesheet.replace("color: #F4F8FA;", "color: #101722;")
        # Smaller teal labels need a deeper shade on pale backgrounds.
        stylesheet += """
            QLabel#brandName, QLabel#eyebrow, QLabel#statusLabel, QLabel#workflowArrow,
            QPushButton#linkButton { color: #087F75; }
            QPushButton#linkButton:disabled { color: #64748B; }
            QLabel#resultImage, QLabel#previewImage { color: #B2C0D3; }
        """
    application.setStyleSheet(stylesheet)


def main() -> int:
    application = QApplication(sys.argv)
    apply_theme(application)
    window = ProjectWindow()
    window.showMaximized()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
