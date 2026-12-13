"""Application-owned image inspection with zoom and drag-to-pan."""

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import (
    QDialog, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
    QPushButton, QVBoxLayout,
)


class ZoomImageView(QGraphicsView):
    zoom_changed = Signal(float)
    MAX_ZOOM = 1.4

    def __init__(self, pixmap: QPixmap, parent=None) -> None:
        super().__init__(parent)
        scene = QGraphicsScene(self)
        self.setScene(scene)
        self.image_item = scene.addPixmap(pixmap)
        scene.setSceneRect(self.image_item.boundingRect())
        self.setBackgroundBrush(Qt.GlobalColor.black)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.fit_mode = True

    def fit_image(self) -> None:
        self.fit_mode = True
        self.resetTransform()
        self.fitInView(self.image_item, Qt.AspectRatioMode.KeepAspectRatio)
        if self.transform().m11() > self.MAX_ZOOM:
            self.scale(self.MAX_ZOOM / self.transform().m11(), self.MAX_ZOOM / self.transform().m11())
        self.zoom_changed.emit(self.transform().m11())

    def actual_size(self) -> None:
        self.fit_mode = False
        self.resetTransform()
        self.zoom_changed.emit(1.0)

    def zoom(self, factor: float, under_mouse: bool = False) -> None:
        current = self.transform().m11()
        target = max(0.001, min(self.MAX_ZOOM, current * factor))
        self.fit_mode = False
        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse if under_mouse
            else QGraphicsView.ViewportAnchor.AnchorViewCenter
        )
        self.scale(target / current, target / current)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.zoom_changed.emit(target)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta:
            self.zoom(1.2 ** max(-4, min(4, delta / 120)), under_mouse=True)
        event.accept()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.fit_mode:
            self.fit_image()

    def mouseDoubleClickEvent(self, event) -> None:
        self.fit_image()
        event.accept()


class ImageViewer(QDialog):
    def __init__(self, pixmap: QPixmap, title: str, parent=None) -> None:
        super().__init__(parent)
        if pixmap.isNull():
            raise ValueError("The image could not be loaded.")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"{title} — Landsat Imaging Lab")
        self.resize(1100, 800)
        self.setMinimumSize(640, 480)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        toolbar = QHBoxLayout()
        self.view = ZoomImageView(pixmap, self)
        self.zoom_label = QLabel()
        self.view.zoom_changed.connect(
            lambda scale: self.zoom_label.setText(f"{scale * 100:.0f}%")
        )
        self.controls = {}
        for text, callback, shortcut in (
            ("Zoom in", lambda: self.view.zoom(1.25), "Ctrl++"),
            ("Zoom out", lambda: self.view.zoom(0.8), "Ctrl+-"),
            ("Fit to window", self.view.fit_image, "Ctrl+0"),
            ("100%", self.view.actual_size, "Ctrl+1"),
        ):
            button = QPushButton(text)
            button.clicked.connect(callback)
            button.setShortcut(shortcut)
            button.setToolTip(f"{text} ({shortcut})")
            toolbar.addWidget(button)
            self.controls[text] = button
        toolbar.addStretch(1)
        toolbar.addWidget(self.zoom_label)
        layout.addLayout(toolbar)
        layout.addWidget(self.view, 1)
        hint = QLabel(f"{pixmap.width()} × {pixmap.height()} px   /   Scroll to zoom · Drag to pan · Double-click to fit")
        hint.setWordWrap(True)
        hint.setObjectName("mutedText")
        layout.addWidget(hint)
        QTimer.singleShot(0, self.view.fit_image)
