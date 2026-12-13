# DomFlock

Code for detecting hosts infected by domain generation algorithm (DGA) families that were not available for training.
A ModernBERT encoder reads the names queried by a host within a window as one sequence and returns a score for every
name and for the window. Half of the infected training windows are filled by a generator prior, which draws a new
random name generator for every window. The window scores of a host can be averaged over successive windows.

## Files

| File | Purpose |
|---|---|
| `data.py` | Loads the two datasets and extracts the registered label of every name |
| `prepare_data.py` | Writes `data/<ds>_cache.pkl` from the raw files |
| `gen.py` | Generator prior (random character, hexadecimal, syllable, dictionary, pseudo-word and perturbation generators) |
| `domflock.py` | Builds the training windows, trains the encoder for every held-out fold and scores the test windows |
| `evaluate.py` | Thresholds at 1% false alarms on benign validation windows; host recall, name recall, co-flag rate, AUC |
| `accumulate.py` | Averages the window scores of a host over T successive windows |
| `run_all.sh` | Runs every experiment in order |

## Data

Place the raw files in `data/`:

- `chrmor_dga_domains_full.csv` from https://github.com/chrmor/DGA_domains_dataset (D1, 25 families)
- `argencon.csv.gz`, the CSV of https://huggingface.co/datasets/harpomaxx/dga-detection compressed with gzip (D2)

The dictionary generator of the prior uses the vocabulary of `bert-base-uncased`, and the encoder is
`answerdotai/ModernBERT-base`; both are fetched by `transformers` on first use.

## Usage

```bash
pip install -r requirements.txt
python prepare_data.py d1 d2
python domflock.py d1 full 0          # dataset, variant (full, noprior, noctx, prior), seed
python evaluate.py
python accumulate.py
```

`bash run_all.sh` runs the whole set of experiments. Every family is held out once in a five-fold family-out
protocol; variants of one generator are held out together. One model trains in a few minutes on a single 8 GB GPU.

## Author

Dr. Mohammed Tawfik, Department of Cyber Security and Cloud Computing, Faculty of Information Technology,
Ajloun National University, Jordan. m.tawfik@anu.edu.jo, ORCID 0000-0002-1227-387X

## License

MIT
