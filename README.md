# WESAD Stress Detection

Progetto d'esame Interfacce Uomo-Macchina, A.A. 2025/26 — Prof.ssa Silvia Corchs.
Università degli Studi dell'Insubria — Laurea triennale in Informatica.

Pipeline di machine learning per la classificazione binaria di stress acuto a partire da segnali fisiologici indossabili (Empatica E4) sul dataset WESAD.

## Risultati principali

- **Logistic Regression**: 94.9% accuracy, F1 macro 0.94 in Leave-One-Subject-Out cross-validation (15 fold)
- **+7.5% sopra Schmidt et al. 2018** (paper baseline del dataset), task allineato alla loro definizione binaria
- Tutti e 4 i classificatori implementati (LR, kNN, RF, SVM RBF) raggiungono accuracy 0.93–0.95
- Innovazione metodologica: normalizzazione PPG personalizzata di Grossi & Gasparini (Signals 2022) testata come strumento di robustezza per soggetti outlier (+6.9 pp su S17)

## Stack tecnologico

- Python 3.11+
- numpy, pandas, scipy
- scikit-learn (classificatori, pipeline, cross-validation)
- neurokit2 (signal processing fisiologico, estrazione feature HRV/EDA)
- matplotlib, seaborn (visualizzazione)

## Setup ambiente

```bash
# Crea virtual environment
python -m venv .venv

# Attiva (Windows)
.venv\Scripts\activate
# oppure (Linux/macOS)
source .venv/bin/activate

# Installa dipendenze
pip install -r requirements.txt
```

## Download dataset

Il dataset WESAD non è incluso nel repository (12+ GB). Scaricarlo da:
**https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx**

Estrarre nell'archivio in `data/raw/`. La struttura attesa è:
```
data/raw/
├── S2/S2.pkl
├── S3/S3.pkl
├── ...
└── S17/S17.pkl
```
(S12 è assente nel dataset originale, è normale.)

## Esecuzione

I notebook vanno eseguiti in ordine, ognuno produce output che il successivo riusa:

| # | Notebook | Tempo | Descrizione |
|---|---|---|---|
| 1 | `01_exploration.ipynb` | 1 min | Caricamento e ispezione segnali |
| 2 | `02_pipeline_dev.ipynb` | 5 min | Preprocessing + segmentazione |
| 3 | `03_features.ipynb` | 7 min | Estrazione 41 feature |
| 4 | `04_feature_selection.ipynb` | 1 min | Analisi correlazioni feature |
| 5 | `05_loso_baseline.ipynb` | 1 min | Baseline Dummy classifier |
| 6 | `06_models_comparison.ipynb` | 3 min | 4 classificatori, nested CV |
| 6b | `06b_ablation_zscore.ipynb` | 2 min | Ablation z-score per soggetto |
| 6c | `06c_schmidt_aligned.ipynb` | 4 min | Riallineamento al paper Schmidt |
| 7 | `07_grossi_normalization.ipynb` | 18 min | Innovazione (Grossi 2022) |

Tempi totali: ~45 minuti su laptop standard.

In alternativa, la maggior parte dei risultati intermedi è già presente in `data/processed/` e `results/`, e i notebook caricano dai file esistenti dove possibile.

**Nota:** i notebook nel pacchetto sono stati eseguiti durante lo sviluppo ma non hanno output salvati inline. Tutti i risultati numerici e i grafici sono comunque disponibili in `results/metrics/` (JSON, CSV) e `results/figures/` (PNG). Per rigenerare gli output inline è sufficiente eseguire i notebook nell'ordine indicato dopo aver scaricato il dataset.

## Struttura del progetto

```
wesad_stress_detection/
├── src/
│   ├── config.py                  # path, parametri, costanti
│   ├── loader.py                  # caricamento WESAD .pkl
│   ├── preprocessing.py           # filtri Butterworth, z-score
│   ├── segmentation.py            # sliding window
│   ├── features.py                # estrazione feature via neurokit2
│   ├── feature_selection.py       # matrice correlazione, selection
│   ├── models.py                  # 4 classificatori
│   ├── validation.py              # LOSO-CV nested grid search
│   └── ppg_normalization.py       # innovazione Grossi 2022
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_pipeline_dev.ipynb
│   ├── 03_features.ipynb
│   ├── 04_feature_selection.ipynb
│   ├── 05_loso_baseline.ipynb
│   ├── 06_models_comparison.ipynb
│   ├── 06b_ablation_zscore.ipynb
│   ├── 06c_schmidt_aligned.ipynb
│   └── 07_grossi_normalization.ipynb
├── data/
│   ├── raw/                       # WESAD originale (da scaricare)
│   └── processed/                 # feature table, finestre segmentate
├── results/
│   ├── figures/                   # grafici PNG per la presentazione
│   └── metrics/                   # JSON con risultati LOSO per modello
├── slides/
│   └── presentazione_wesad.pptx   # 15 slide presentazione esame
├── README.md                      # questo file
├── requirements.txt               # dipendenze Python
└── .gitignore
```

## Risultati salvati

Tutti i risultati intermedi e finali sono in `results/`:

- `results/metrics/loso_{LR,kNN,RF,SVM}_schmidt.json` — metriche LOSO per ogni classificatore (task Schmidt-aligned)
- `results/metrics/loso_{LR,kNN,RF,SVM}_grossi_schmidt.json` — idem con normalizzazione Grossi
- `results/metrics/loso_svm_no_zscore.json` — ablation z-score
- `results/metrics/comparison_grossi_vs_standard.csv` — tabella riassuntiva
- `results/figures/*.png` — tutti i grafici della presentazione

## Riferimenti

- **Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018).** *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection.* ICMI '18.
- **Gasparini, F., et al. (2022).** *Personalized PPG normalization based on subject heartbeat in resting state condition.* Signals 3(2), 249-265.
- **Koelstra, S., et al. (2012).** *DEAP: A Database for Emotion Analysis Using Physiological Signals.* IEEE Trans. Affective Computing 3(1).

## Licenza

Progetto accademico, uso didattico.
