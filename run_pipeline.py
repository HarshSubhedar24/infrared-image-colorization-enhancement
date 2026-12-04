"""Run the complete infrared processing pipeline for one selected scene."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from threading import Event, Thread
from pathlib import Path
from typing import Callable, Literal

from scene_selection import select_scene_directory


STAGES = (
    ("RGB preparation", "rgb_combine.py"),
    ("Thermal preprocessing", "thermal_preprocessing.py"),
    ("ESRGAN inference", "run_esrgan_inference.py"),
    ("Pix2Pix thermal alignment", "align_enhanced_thermal.py"),
    ("Pix2Pix inference", "run_pix2pix_inference.py"),
)


REQUIRED_BANDS = ("SR_B2", "SR_B3", "SR_B4", "ST_B10")
StageStatus = Literal["started", "completed", "failed", "cancelled"]
StageCallback = Callable[[str, StageStatus, int, int], None]
OutputCallback = Callable[[str], None]


class PipelineCancelledError(Exception):
    """Raised when a user requests cancellation of an active pipeline."""


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
        )
        if process.poll() is None:
            process.kill()
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _print_console(message: str) -> None:
    """Print safely when the Windows console cannot represent all Unicode."""
    encoding = sys.stdout.encoding or "utf-8"
    printable_message = message.encode(encoding, errors="replace").decode(encoding)
    print(printable_message, flush=True)


def validate_scene_inputs(scene_directory: Path) -> None:
    """Fail early when a selected scene is not a complete Landsat scene."""
    available_names = [
        file_path.name.upper()
        for file_path in scene_directory.rglob("*")
        if file_path.is_file()
    ]
    missing_bands = [
        band
        for band in REQUIRED_BANDS
        if not any(band in file_name for file_name in available_names)
    ]
    if missing_bands:
        raise FileNotFoundError(
            f"Selected scene has no usable Landsat input files: {scene_directory}\n"
            f"Missing bands: {', '.join(missing_bands)}\n"
            "Add the complete Landsat scene files or select another scene."
        )


def run_pipeline(
    scene_directory: Path,
    stage_callback: StageCallback | None = None,
    output_callback: OutputCallback | None = None,
    show_preview: bool = False,
    cancel_event: Event | None = None,
) -> Path:
    """Run all processing stages for a scene and return its Output directory.

    Call this function from a GUI worker thread. Callbacks run synchronously
    in that worker thread and should forward events to the GUI using its
    thread-safe signal mechanism. When provided, ``cancel_event`` terminates
    the active stage process tree and raises ``PipelineCancelledError``.
    """
    scene_directory = scene_directory.expanduser().resolve()
    if not scene_directory.is_dir():
        raise FileNotFoundError(f"Scene directory does not exist: {scene_directory}")
    validate_scene_inputs(scene_directory)
    environment = os.environ.copy()
    environment["INFRARED_SCENE_DIRECTORY"] = str(scene_directory)
    environment["INFRARED_SHOW_PREVIEW"] = "1" if show_preview else "0"
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"

    project_directory = Path(__file__).resolve().parent
    total_stages = len(STAGES)
    for stage_number, (stage_name, script_name) in enumerate(STAGES, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise PipelineCancelledError("Processing was stopped by the user.")
        message = f"Starting {stage_name} ({stage_number}/{total_stages})"
        _print_console(f"\n{'=' * 60}\n{message}\n{'=' * 60}")
        if output_callback is not None:
            output_callback(message)
        if stage_callback is not None:
            stage_callback(stage_name, "started", stage_number, total_stages)
        if cancel_event is not None and cancel_event.is_set():
            if stage_callback is not None:
                stage_callback(stage_name, "cancelled", stage_number, total_stages)
            raise PipelineCancelledError("Processing was stopped by the user.")

        command = [sys.executable, str(project_directory / script_name)]
        try:
            process_options = (
                {"start_new_session": True} if os.name != "nt" else {}
            )
            process = subprocess.Popen(
                command,
                cwd=project_directory,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **process_options,
            )
        except OSError:
            if stage_callback is not None:
                stage_callback(stage_name, "failed", stage_number, total_stages)
            raise
        if process.stdout is None:
            raise RuntimeError(f"Unable to capture output from {script_name}.")
        monitor_stopped = Event()
        monitor_errors: list[Exception] = []

        def watch_for_cancellation() -> None:
            while not monitor_stopped.wait(0.1):
                if cancel_event is None or not cancel_event.is_set():
                    continue
                try:
                    _terminate_process_tree(process)
                except (OSError, subprocess.SubprocessError) as error:
                    monitor_errors.append(error)
                    if process.poll() is None:
                        process.kill()
                return

        cancellation_monitor = Thread(
            target=watch_for_cancellation,
            name=f"cancel-{stage_name}",
            daemon=True,
        )
        cancellation_monitor.start()
        try:
            with process.stdout:
                for line in process.stdout:
                    output_line = line.rstrip("\r\n")
                    _print_console(output_line)
                    if output_callback is not None:
                        output_callback(output_line)
            return_code = process.wait()
        finally:
            monitor_stopped.set()
            cancellation_monitor.join()
        if cancel_event is not None and cancel_event.is_set():
            if output_callback is not None:
                for error in monitor_errors:
                    output_callback(f"Warning while stopping the stage process: {error}")
            if stage_callback is not None:
                stage_callback(stage_name, "cancelled", stage_number, total_stages)
            raise PipelineCancelledError("Processing was stopped by the user.")
        if return_code != 0:
            if stage_callback is not None:
                stage_callback(stage_name, "failed", stage_number, total_stages)
            raise subprocess.CalledProcessError(return_code, command)

        message = f"Completed {stage_name} ({stage_number}/{total_stages})"
        _print_console(f"\n{message}")
        if output_callback is not None:
            output_callback(message)
        if stage_callback is not None:
            stage_callback(stage_name, "completed", stage_number, total_stages)

    if cancel_event is not None and cancel_event.is_set():
        raise PipelineCancelledError("Processing was stopped by the user.")
    output_directory = scene_directory / "Output"
    message = f"Pipeline completed successfully for {scene_directory}."
    _print_console(f"\n{message}")
    if output_callback is not None:
        output_callback(message)
    return output_directory


def main() -> None:
    run_pipeline(select_scene_directory())


if __name__ == "__main__":
    main()
