# BioSemi64 EEG Pipeline Tools

This folder contains the automated preprocessing pipeline and the optional desktop GUI built around MNE-Python.

## 1. Create a Python environment

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

> The GUI depends on [PySide6](https://doc.qt.io/qtforpython/) which requires Python 3.8+ and the Qt libraries distributed with the wheel.

## 2. Organise your data

```
project/
├── raw/            # BioSemi .bdf recordings (e.g. S01_task.bdf)
└── derivatives/    # The pipeline writes its outputs here
```

Place the `scripts/` folder alongside these directories.

## 3. Run the command-line pipeline

The classic batch mode scans `raw/` for `.bdf` files and reproduces the original script's behaviour.

```bash
python -m scripts.biosemi_pipeline
```

Use the optional arguments to override defaults:

```bash
python -m scripts.biosemi_pipeline --raw ~/data/raw --deriv ~/data/derivatives --params params.json
```

Where `params.json` contains any subset of the keys exposed in `PARAMS`.

## 4. Launch the GUI

```bash
python -m scripts.biosemi_gui
```

1. Choose the `raw` and `derivatives` directories.
2. Adjust the preprocessing parameters if necessary.
3. Click **Lancer le pipeline** to start the batch.
4. Monitor progress, inspect logs, and open generated reports directly from the interface.

Use the **Arrêter** button to cancel the remaining subjects gracefully.

## 5. Troubleshooting

- Ensure the BioSemi status channel is correctly detected (Status/STI014/Trigger). If it isn't, specify the exact name via the GUI or by editing `PARAMS["stim_channel"]`.
- When running on headless servers, skip the GUI and rely on the CLI mode, or use an X11 forwarding solution.
- Keep an eye on the `logs/` sub-folder inside each subject directory for detailed JSON traces of the processing steps.

For more advanced changes (custom event IDs, bespoke figures, etc.), edit `scripts/biosemi_pipeline.py` and restart the GUI.
