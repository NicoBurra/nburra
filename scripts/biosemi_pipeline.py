#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
EEG Pipeline – BioSemi64 (v2.8.2 unified paths)
===============================================

Pipeline automatisé pour fichiers BioSemi64 (.BDF) situés dans ../raw/

Chaque sujet reçoit un dossier ../derivatives/{subject}/ contenant :
    - Données prétraitées (.fif)
    - Époques et ERPs individuels
    - Effets principaux (Emotion, Gaze)
    - ICA (.fif + report .html)
    - Figures et logs (.json)

Un résumé global est généré dans ../derivatives/pipeline_summary.csv

Compatibilité : MNE ≥ 1.6, Python ≥ 3.10
Auteur : Dr Nicolas Burra – ESC Lab, Université de Genève
"""

import json
import csv
import re
import time
from copy import deepcopy
from pathlib import Path
from datetime import datetime
from threading import Event
from typing import Callable, Dict, List, Optional, Tuple

import mne
import numpy as np
import matplotlib.pyplot as plt


# ======================================================
# PARAMÈTRES GÉNÉRAUX
# ======================================================
PARAMS = {
    "l_freq": 0.1,
    "h_freq": 30.0,
    "notch_freq": 50.0,
    "resample_sfreq": 512,
    "ref_choice": "average",  # ou "mastoids"
    "use_montage": True,
    "ica_hpass": 1.0,
    "ica_method": "fastica",
    "ica_var_explained": 0.99,
    "ica_random_state": 97,
    "ica_decim": 3,
    "epoch_tmin": -0.2,
    "epoch_tmax": 1.0,
    "baseline": (-0.2, 0),
    "reject_peak2peak": {"eeg": 100e-6},
    "stim_channel": "Status",
    "shortest_event": 1,
    "event_id": {
        "Fear_Straight": 10, "Fear_Averted": 11,
        "Anger_Straight": 20, "Anger_Averted": 21,
        "Ambiguous_Straight": 30, "Ambiguous_Averted": 31
    },
    "figure_times": [0.17, 0.25, 0.55, 0.8],
    "plot_interactives": False,
    "save_figures": True,
    "n_jobs": "auto"
}


LOGGER: Optional[Callable[[str, str], None]] = None


# ======================================================
# UTILITAIRES
# ======================================================
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return super().default(obj)


def set_logger(logger: Optional[Callable[[str, str], None]]) -> None:
    """Allow external callers (CLI/GUI) to override the logging callback."""

    global LOGGER
    LOGGER = logger


def log(msg: str, level: str = "info") -> None:
    colors = {"info": "\033[94m", "ok": "\033[92m",
              "warn": "\033[93m", "error": "\033[91m"}
    if LOGGER is not None:
        LOGGER(msg, level)
        return
    print(f"{colors.get(level, '')}{msg}\033[0m")


def resolve_n_jobs(n_jobs):
    return None if isinstance(n_jobs, str) and n_jobs.lower() == "auto" else n_jobs


def find_first(raw, patterns):
    for pat in patterns:
        for ch in raw.ch_names:
            if re.fullmatch(pat, ch, flags=re.IGNORECASE):
                return ch
    return None


def detect_aux_channels(raw, params: Dict[str, object]):
    stim_guess = find_first(raw, [r"Status", r"STI ?0?14", r"Trigger", r"TRIGGER"])
    if stim_guess is None:
        raise RuntimeError("Aucun canal de stimulation détecté (Status/STI014/Trigger).")
    params["stim_channel"] = stim_guess
    raw.set_channel_types({stim_guess: "stim"})

    EXG = {i: find_first(raw, [f"EXG ?{i}"]) for i in range(1, 9)}
    rename_map, ch_types = {}, {}
    mapping = {
        "HEOG_left":  ("EXG1", "eog"),
        "HEOG_right": ("EXG2", "eog"),
        "VEOG_upper": ("EXG3", "eog"),
        "VEOG_lower": ("EXG4", "eog"),
        "Mastoid_left":  ("EXG5", "misc"),
        "Mastoid_right": ("EXG6", "misc")
    }
    for new, (old, typ) in mapping.items():
        if EXG[int(old[-1])] in raw.ch_names:
            rename_map[EXG[int(old[-1])]] = new
            ch_types[new] = typ
    if rename_map:
        raw.rename_channels(rename_map)
        raw.set_channel_types(ch_types)
    log(f"[Typage] Canaux auxiliaires : {rename_map}", "ok")


def safe_bipolar(inst, anode, cathode, name):
    if all(ch in inst.ch_names for ch in (anode, cathode)):
        mne.set_bipolar_reference(inst, anode, cathode, ch_name=name, drop_refs=False, copy=False)
        inst.set_channel_types({name: "eog"})
        log(f"[Bipolaire] {name} = {anode}-{cathode}", "ok")


def auto_scale_evokeds(evokeds_dict):
    all_data = np.concatenate([e.data for e in evokeds_dict.values() if e is not None], axis=1)
    amp = np.percentile(np.abs(all_data - np.mean(all_data)), 99)
    ylim = min(amp * 1.5, 40e-6)
    return dict(eeg=(-ylim, ylim))


# ======================================================
# PIPELINE (UN SUJET)
# ======================================================
def process_file(bdf_path: Path, deriv_root: Path, params: Dict[str, object]):
    start_time = time.time()
    subject = Path(bdf_path).stem.split("_")[0].replace("S", "")
    base_dir = deriv_root / f"S{subject}"
    figs_dir, logs_dir = base_dir / "figures", base_dir / "logs"
    figs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    n_jobs = resolve_n_jobs(params["n_jobs"])

    log(f"\n=== Traitement du sujet S{subject} ===", "info")

    try:
        # --- 1. Chargement ---
        raw = mne.io.read_raw_bdf(bdf_path, preload=True)
        log(f"[Chargement] {bdf_path.name} ({len(raw.ch_names)} canaux, sfreq={raw.info['sfreq']} Hz)", "ok")
        for ch in ("EXG7", "EXG8"):
            if ch in raw.ch_names:
                raw.drop_channels(ch)

        # --- 2. Détection & typage canaux ---
        detect_aux_channels(raw, params)

        # --- 3. Montage ---
        if params["use_montage"]:
            montage = mne.channels.make_standard_montage("biosemi64")
            raw.set_montage(montage, on_missing="warn")
            log("[Montage] BioSemi64 appliqué.", "ok")

        # --- 4. Filtres ---
        nf = params["notch_freq"]
        raw.notch_filter(freqs=[nf, 2*nf], fir_design="firwin", n_jobs=n_jobs)
        raw.filter(l_freq=params["l_freq"], h_freq=params["h_freq"],
                   fir_design="firwin", n_jobs=n_jobs)
        log("[Filtrage] Notch + passe-bande 0.1–30 Hz appliqués.", "ok")

        # --- 5. Référence + Resampling ---
        raw.set_eeg_reference(params["ref_choice"])
        raw.resample(params["resample_sfreq"])
        log(f"[Resampling] → {params['resample_sfreq']} Hz", "ok")

        # --- 6. Bipolaires ---
        safe_bipolar(raw, "HEOG_left", "HEOG_right", "HEOG")
        safe_bipolar(raw, "VEOG_upper", "VEOG_lower", "VEOG")

        # --- 7. ICA ---
        raw_ica = raw.copy().filter(params["ica_hpass"], None, fir_design="firwin", n_jobs=n_jobs)
        rank = mne.compute_rank(raw_ica, tol=1e-6)
        ica = mne.preprocessing.ICA(n_components=params["ica_var_explained"],
                                    method=params["ica_method"],
                                    random_state=params["ica_random_state"],
                                    max_iter="auto")
        ica.fit(raw_ica, decim=params["ica_decim"])
        eog_inds = []
        for ch in ("HEOG", "VEOG"):
            if ch in raw.ch_names:
                inds, _ = ica.find_bads_eog(raw, ch_name=ch)
                eog_inds.extend(inds)
        ica.exclude = sorted(set(eog_inds))
        ica.apply(raw)
        ica.save(base_dir / f"S{subject}_ica.fif", overwrite=True)
        ica.generate_report().save(base_dir / f"S{subject}_ica_report.html", overwrite=True)
        log(f"[ICA] Rang={rank} | Composantes supprimées={ica.exclude}", "ok")

        # --- 8. Événements ---
        events = mne.find_events(raw, stim_channel=params["stim_channel"],
                                 shortest_event=params["shortest_event"])
        log(f"[Événements] {len(events)} trouvés | codes={np.unique(events[:,2]).tolist()}", "ok")

        # --- 9. Epochs & ERPs ---
        epochs = mne.Epochs(raw, events, event_id=params["event_id"],
                            tmin=params["epoch_tmin"], tmax=params["epoch_tmax"],
                            baseline=params["baseline"],
                            reject=params["reject_peak2peak"],
                            preload=True)
        evokeds = {cond: epochs[cond].average() for cond in params["event_id"] if cond in epochs.event_id}

        # --- 10. Sauvegardes ---
        raw.save(base_dir / f"S{subject}_preproc_raw.fif", overwrite=True)
        epochs.save(base_dir / f"S{subject}_epochs.fif", overwrite=True)
        for cond, evk in evokeds.items():
            evk.save(base_dir / f"S{subject}_{cond}-ave.fif", overwrite=True)

        # --- 11. Effets principaux ---
        log("[Effets principaux] Calcul des moyennes factorisées…", "info")
        factors = {
            "Emotion_Fear": ["Fear_Straight", "Fear_Averted"],
            "Emotion_Anger": ["Anger_Straight", "Anger_Averted"],
            "Emotion_Ambiguous": ["Ambiguous_Straight", "Ambiguous_Averted"],
            "Gaze_Straight": ["Fear_Straight", "Anger_Straight", "Ambiguous_Straight"],
            "Gaze_Averted": ["Fear_Averted", "Anger_Averted", "Ambiguous_Averted"]
        }
        main_evokeds = {}
        for name, conds in factors.items():
            present = [evokeds[c] for c in conds if c in evokeds]
            if not present:
                continue
            main_evokeds[name] = mne.grand_average(present)
            main_evokeds[name].save(base_dir / f"S{subject}_{name}-ave.fif", overwrite=True)

        # --- 12. Figures ---
        if params["save_figures"]:
            ylims = auto_scale_evokeds(main_evokeds)
            for name, evk in main_evokeds.items():
                if "Fz" in evk.ch_names:
                    fig = evk.plot(picks="Fz", show=False, ylim=ylims, titles=f"{name} – Fz")
                    fig.savefig(figs_dir / f"S{subject}_{name}_Fz.png", dpi=150, bbox_inches="tight")
                    plt.close(fig)
                topo = evk.plot_topomap(times=params["figure_times"], time_unit="s", show=False)
                topo.savefig(figs_dir / f"S{subject}_{name}_topo.png", dpi=150, bbox_inches="tight")
                plt.close(topo)

        # --- 13. Log final ---
        elapsed = round(time.time() - start_time, 1)
        log_data = {
            "subject": f"S{subject}",
            "datetime": datetime.now().isoformat(timespec="seconds"),
            "mne_version": mne.__version__,
            "rank_estimated": rank,
            "ica_excluded": ica.exclude,
            "n_events": len(events),
            "event_codes": np.unique(events[:, 2]).tolist(),
            "n_epochs": len(epochs),
            "conditions": list(evokeds.keys()),
            "main_effects": list(main_evokeds.keys()),
            "elapsed_s": elapsed
        }
        with open(logs_dir / f"S{subject}_pipeline_log.json", "w") as f:
            json.dump(log_data, f, indent=2, cls=NumpyEncoder)
        log(f"✅ Sujet S{subject} traité avec succès en {elapsed} s", "ok")
        return log_data

    except Exception as e:
        log(f"❌ Erreur sur S{subject}: {e}", "error")
        return {"subject": f"S{subject}", "error": str(e)}


def prepare_params(overrides: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    params = deepcopy(PARAMS)
    if overrides:
        for key, value in overrides.items():
            params[key] = value
    return params


def run_batch(
    raw_dir: Path,
    deriv_root: Path,
    params: Optional[Dict[str, object]] = None,
    *,
    write_summary: bool = True,
    progress_callback: Optional[Callable[[int, int, Dict[str, object]], None]] = None,
    stop_event: Optional[Event] = None,
) -> Tuple[List[Dict[str, object]], Optional[Path]]:
    raw_dir = Path(raw_dir)
    deriv_root = Path(deriv_root)

    if not raw_dir.exists():
        raise FileNotFoundError(f"Dossier raw introuvable : {raw_dir}")

    deriv_root.mkdir(exist_ok=True)
    run_params = prepare_params(params)

    bdf_files = sorted(raw_dir.glob("*.bdf"))
    if not bdf_files:
        raise RuntimeError("Aucun fichier .bdf trouvé dans /raw")

    all_logs: List[Dict[str, object]] = []
    total = len(bdf_files)
    summary_path = deriv_root / "pipeline_summary.csv"

    log(f"--- {total} fichiers détectés ---", "info")

    for idx, bdf in enumerate(bdf_files, start=1):
        if stop_event is not None and stop_event.is_set():
            log("⚠️ Traitement interrompu par l'utilisateur.", "warn")
            break

        info = process_file(bdf, deriv_root, run_params)
        all_logs.append(info)

        if progress_callback is not None:
            progress_callback(idx, total, info)

    if write_summary and all_logs:
        keys = [
            "subject",
            "n_epochs",
            "n_events",
            "rank_estimated",
            "ica_excluded",
            "conditions",
            "main_effects",
            "elapsed_s",
            "error",
        ]
        with open(summary_path, "w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=keys)
            writer.writeheader()
            for entry in all_logs:
                row: Dict[str, object] = {}
                for key in keys:
                    value = entry.get(key, "")
                    if isinstance(value, (list, tuple)):
                        value = ";".join(map(str, value))
                    row[key] = value
                writer.writerow(row)

        log(f"\n=== Pipeline terminé pour {len(all_logs)} sujets ===", "ok")
        log(f"📄 Résumé global : {summary_path}", "ok")
    elif write_summary and not all_logs:
        log("⚠️ Aucun sujet traité, résumé non généré.", "warn")

    return all_logs, summary_path if write_summary and all_logs else None


# ======================================================
# BOUCLE BATCH + CSV GLOBAL
# ======================================================
if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "raw"
    deriv_root = root / "derivatives"

    try:
        run_batch(raw_dir, deriv_root, write_summary=True)
    except FileNotFoundError as exc:
        log(f"❌ {exc}", "error")
        raise SystemExit
    except RuntimeError as exc:
        log(f"❌ {exc}", "error")
        raise SystemExit
