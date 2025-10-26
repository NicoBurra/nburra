"""PySide6-based interface for launching the BioSemi64 preprocessing pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from threading import Event
from typing import Dict, Optional

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QProgressBar,
    QDoubleSpinBox,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from scripts.biosemi_pipeline import PARAMS, prepare_params, run_batch, set_logger


class ParamsEditor(QWidget):
    """Widget exposing the main pipeline hyper-parameters."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._form = QFormLayout()
        self._form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.setLayout(self._form)

        defaults = prepare_params()

        self.l_freq = self._create_double_spin(defaults["l_freq"], 0.0, 10.0, 0.1)
        self.h_freq = self._create_double_spin(defaults["h_freq"], 1.0, 200.0, 0.5)
        self.notch_freq = self._create_double_spin(defaults["notch_freq"], 10.0, 200.0, 1.0)
        self.resample_sfreq = self._create_spin(int(defaults["resample_sfreq"]), 64, 2048, 16)

        self.ref_choice = QComboBox()
        self.ref_choice.addItems(["average", "mastoids"])
        self.ref_choice.setCurrentText(str(defaults["ref_choice"]))

        self.use_montage = QCheckBox()
        self.use_montage.setChecked(bool(defaults["use_montage"]))

        self.ica_hpass = self._create_double_spin(defaults["ica_hpass"], 0.0, 10.0, 0.1)
        self.ica_method = QComboBox()
        self.ica_method.addItems(["fastica", "picard", "infomax"])
        self.ica_method.setCurrentText(str(defaults["ica_method"]))
        self.ica_var_explained = self._create_double_spin(float(defaults["ica_var_explained"]), 0.1, 1.0, 0.01)
        self.ica_var_explained.setDecimals(3)
        self.ica_random_state = self._create_spin(int(defaults["ica_random_state"]), -1_000_000, 1_000_000, 1)
        self.ica_decim = self._create_spin(int(defaults["ica_decim"]), 1, 10, 1)

        self.epoch_tmin = self._create_double_spin(defaults["epoch_tmin"], -5.0, 0.0, 0.01)
        self.epoch_tmax = self._create_double_spin(defaults["epoch_tmax"], 0.0, 5.0, 0.01)

        baseline = defaults["baseline"]
        self.baseline_start = self._create_double_spin(baseline[0], -5.0, 0.0, 0.01)
        self.baseline_end = self._create_double_spin(baseline[1], -0.5, 1.0, 0.01)

        reject = defaults["reject_peak2peak"].get("eeg", 100e-6)
        self.reject_eeg = self._create_double_spin(reject, 1e-6, 500e-6, 1e-6)
        self.reject_eeg.setDecimals(9)

        self.stim_channel = QLineEdit(str(defaults["stim_channel"]))
        self.shortest_event = self._create_spin(int(defaults["shortest_event"]), 1, 10, 1)

        self.figure_times = QLineEdit(", ".join(str(t) for t in defaults["figure_times"]))
        self.plot_interactives = QCheckBox()
        self.plot_interactives.setChecked(bool(defaults["plot_interactives"]))
        self.save_figures = QCheckBox()
        self.save_figures.setChecked(bool(defaults["save_figures"]))

        self.n_jobs = QLineEdit(str(defaults["n_jobs"]))

        self.event_id = QTextEdit(json.dumps(defaults["event_id"], indent=2))

        # Populate layout
        self._form.addRow("Passe-haut (Hz)", self.l_freq)
        self._form.addRow("Passe-bas (Hz)", self.h_freq)
        self._form.addRow("Notch (Hz)", self.notch_freq)
        self._form.addRow("Resampling (Hz)", self.resample_sfreq)
        self._form.addRow("Référence", self.ref_choice)
        self._form.addRow("Appliquer montage", self.use_montage)
        self._form.addRow("ICA high-pass (Hz)", self.ica_hpass)
        self._form.addRow("ICA méthode", self.ica_method)
        self._form.addRow("ICA variance", self.ica_var_explained)
        self._form.addRow("ICA random state", self.ica_random_state)
        self._form.addRow("ICA décimation", self.ica_decim)
        self._form.addRow("Epoch tmin (s)", self.epoch_tmin)
        self._form.addRow("Epoch tmax (s)", self.epoch_tmax)
        self._form.addRow("Baseline début (s)", self.baseline_start)
        self._form.addRow("Baseline fin (s)", self.baseline_end)
        self._form.addRow("Reject EEG (V)", self.reject_eeg)
        self._form.addRow("Canal stim", self.stim_channel)
        self._form.addRow("Durée min évènement", self.shortest_event)
        self._form.addRow("Temps figures (s)", self.figure_times)
        self._form.addRow("Figures interactives", self.plot_interactives)
        self._form.addRow("Sauvegarder figures", self.save_figures)
        self._form.addRow("n_jobs", self.n_jobs)
        self._form.addRow("Event ID (JSON)", self.event_id)

    def _create_spin(self, value: int, minimum: int, maximum: int, step: int) -> QSpinBox:
        widget = QSpinBox()
        widget.setRange(minimum, maximum)
        widget.setSingleStep(step)
        widget.setValue(value)
        return widget

    def _create_double_spin(self, value: float, minimum: float, maximum: float, step: float) -> QDoubleSpinBox:
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setSingleStep(step)
        widget.setDecimals(4 if step < 0.1 else 2)
        widget.setValue(value)
        return widget

    def to_params(self) -> Dict[str, object]:
        params = prepare_params()
        params["l_freq"] = float(self.l_freq.value())
        params["h_freq"] = float(self.h_freq.value())
        params["notch_freq"] = float(self.notch_freq.value())
        params["resample_sfreq"] = int(self.resample_sfreq.value())
        params["ref_choice"] = self.ref_choice.currentText()
        params["use_montage"] = bool(self.use_montage.isChecked())
        params["ica_hpass"] = float(self.ica_hpass.value())
        params["ica_method"] = self.ica_method.currentText()
        params["ica_var_explained"] = float(self.ica_var_explained.value())
        params["ica_random_state"] = int(self.ica_random_state.value())
        params["ica_decim"] = int(self.ica_decim.value())
        params["epoch_tmin"] = float(self.epoch_tmin.value())
        params["epoch_tmax"] = float(self.epoch_tmax.value())
        params["baseline"] = (float(self.baseline_start.value()), float(self.baseline_end.value()))
        params["reject_peak2peak"] = {"eeg": float(self.reject_eeg.value())}
        params["stim_channel"] = self.stim_channel.text().strip() or params["stim_channel"]
        params["shortest_event"] = int(self.shortest_event.value())
        params["figure_times"] = self._parse_float_list(self.figure_times.text())
        params["plot_interactives"] = bool(self.plot_interactives.isChecked())
        params["save_figures"] = bool(self.save_figures.isChecked())
        params["n_jobs"] = self._parse_n_jobs(self.n_jobs.text())

        try:
            params["event_id"] = json.loads(self.event_id.toPlainText())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Event ID JSON invalide: {exc}") from exc

        return params

    @staticmethod
    def _parse_float_list(text: str) -> list[float]:
        values = []
        for chunk in text.split(','):
            stripped = chunk.strip()
            if not stripped:
                continue
            values.append(float(stripped))
        return values

    @staticmethod
    def _parse_n_jobs(text: str):
        stripped = text.strip()
        if not stripped:
            return PARAMS["n_jobs"]
        if stripped.lower() == "auto":
            return "auto"
        return int(stripped)


class PipelineWorker(QThread):
    progress = Signal(int, int, dict)
    log_message = Signal(str, str)
    finished = Signal(list, object)
    failed = Signal(str)

    def __init__(self, raw_dir: Path, deriv_root: Path, params: Dict[str, object], parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.raw_dir = Path(raw_dir)
        self.deriv_root = Path(deriv_root)
        self.params = params
        self._stop_event = Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:  # type: ignore[override]
        def gui_logger(message: str, level: str) -> None:
            self.log_message.emit(message, level)

        def progress(current: int, total: int, info: dict) -> None:
            self.progress.emit(current, total, info)

        set_logger(gui_logger)
        try:
            logs, summary_path = run_batch(
                self.raw_dir,
                self.deriv_root,
                params=self.params,
                write_summary=True,
                progress_callback=progress,
                stop_event=self._stop_event,
            )
            self.finished.emit(logs, summary_path)
        except Exception as exc:  # pragma: no cover - surfaced to GUI
            self.failed.emit(str(exc))
        finally:
            set_logger(None)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Pipeline BioSemi64")
        self.resize(1000, 720)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        layout.addWidget(self._build_paths_group())

        params_group = QGroupBox("Paramètres")
        params_layout = QVBoxLayout()
        self.params_editor = ParamsEditor()
        params_layout.addWidget(self.params_editor)
        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        layout.addWidget(self._build_controls())
        layout.addWidget(self._build_table())
        layout.addWidget(self._build_logs())

        self.worker: Optional[PipelineWorker] = None

    def _build_paths_group(self) -> QWidget:
        group = QGroupBox("Chemins")
        form = QFormLayout()

        self.raw_edit = QLineEdit()
        self.deriv_edit = QLineEdit()

        raw_btn = QPushButton("Parcourir…")
        raw_btn.clicked.connect(lambda: self._choose_directory(self.raw_edit))
        deriv_btn = QPushButton("Parcourir…")
        deriv_btn.clicked.connect(lambda: self._choose_directory(self.deriv_edit))

        raw_layout = QHBoxLayout()
        raw_layout.addWidget(self.raw_edit)
        raw_layout.addWidget(raw_btn)
        deriv_layout = QHBoxLayout()
        deriv_layout.addWidget(self.deriv_edit)
        deriv_layout.addWidget(deriv_btn)

        form.addRow("Dossier raw", raw_layout)
        form.addRow("Dossier dérivés", deriv_layout)
        group.setLayout(form)
        return group

    def _build_controls(self) -> QWidget:
        box = QGroupBox("Exécution")
        layout = QHBoxLayout()

        self.start_btn = QPushButton("Lancer le pipeline")
        self.stop_btn = QPushButton("Arrêter")
        self.stop_btn.setEnabled(False)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)

        self.start_btn.clicked.connect(self._start_pipeline)
        self.stop_btn.clicked.connect(self._stop_pipeline)

        layout.addWidget(self.start_btn)
        layout.addWidget(self.stop_btn)
        layout.addWidget(self.progress)
        box.setLayout(layout)
        return box

    def _build_table(self) -> QWidget:
        group = QGroupBox("Sujets traités")
        layout = QVBoxLayout()
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Sujet", "Statut", "Détails"])
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)
        group.setLayout(layout)
        return group

    def _build_logs(self) -> QWidget:
        group = QGroupBox("Logs")
        layout = QVBoxLayout()
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        layout.addWidget(self.log_view)
        group.setLayout(layout)
        return group

    def _choose_directory(self, line_edit: QLineEdit) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Sélectionner un dossier", str(Path.cwd()))
        if directory:
            line_edit.setText(directory)

    def _start_pipeline(self) -> None:
        raw_text = self.raw_edit.text().strip()
        raw_dir = Path(raw_text) if raw_text else Path.cwd() / "raw"
        deriv_text = self.deriv_edit.text().strip()
        deriv_dir = Path(deriv_text) if deriv_text else raw_dir.parent / "derivatives"

        if not raw_dir.exists():
            QMessageBox.warning(self, "Dossier manquant", f"Le dossier raw est introuvable: {raw_dir}")
            return

        try:
            params = self.params_editor.to_params()
        except ValueError as exc:
            QMessageBox.critical(self, "Paramètres invalides", str(exc))
            return

        self.table.setRowCount(0)
        self.log_view.clear()
        self.progress.setRange(0, 0)
        self.progress.setValue(0)

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

        self.worker = PipelineWorker(raw_dir, deriv_dir, params)
        self.worker.progress.connect(self._on_progress)
        self.worker.log_message.connect(self._append_log)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _stop_pipeline(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self._append_log("Arrêt demandé par l'utilisateur.", "warn")
        self.stop_btn.setEnabled(False)

    def _on_progress(self, current: int, total: int, info: dict) -> None:
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(current)

        row = self.table.rowCount()
        self.table.insertRow(row)
        subject = info.get("subject", "?")
        status = "Succès" if "error" not in info else "Erreur"
        details = info.get("error") or f"{info.get('n_epochs', '—')} epochs, {info.get('n_events', '—')} events"

        self.table.setItem(row, 0, QTableWidgetItem(subject))
        self.table.setItem(row, 1, QTableWidgetItem(status))
        self.table.setItem(row, 2, QTableWidgetItem(details))

    def _append_log(self, message: str, level: str) -> None:
        self.log_view.appendPlainText(f"[{level.upper()}] {message}")

    def _on_finished(self, logs: list, summary_path: Optional[Path]) -> None:
        self._append_log(f"Traitement terminé ({len(logs)} sujets traités).", "ok")
        if summary_path:
            self._append_log(f"Résumés enregistrés: {summary_path}", "ok")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None

    def _on_failed(self, message: str) -> None:
        self._append_log(message, "error")
        QMessageBox.critical(self, "Erreur pipeline", message)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
