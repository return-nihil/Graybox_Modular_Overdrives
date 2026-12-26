# Gray-box modelling of overdrive pedals

Training code of the gray-box models GB-C, GB-F and GB-R.

> **TODO: cite.** Francesco Ardan Dal Rí, Nicola Conci, "Modular and Generalized Gray-Box Architectures for Interpretable Parametric Analog Overdrive Modeling". Under review.

## Setup

```bash
pip install -r requirements.txt
```

Set the paths of the dataset in `config.yaml`: `data.dry_wav` (dry input) and `data.recordings` (pedal recordings,
with `{pedal}`, `{gain}` and `{tone}` filled in by the code). Every other setting is also in `config.yaml`.

## 1. Prepare the data (once per pedal)

```bash
python prepare_data.py --pedal janray
python prepare_data.py --pedal ocd
python prepare_data.py --pedal redllama
```

This writes the chunk table of each pedal to `data/` (chunk positions and the split of every fold).

## 2. Train

One model, one pedal, one fold:

```bash
python train.py --pedal janray --model GB-R --fold 0 --device cuda:0 --run 2026-12-26_15-00
```

- `--model`: `GB-C`, `GB-F` or `GB-R`
- `--fold`: `0` to `4`
- `--run`: name of the run folder (default: current date and time); use the same name for all trainings of one
  experiment

Arguments left out are taken from `config.yaml`. Results go to `runs/<run>/<pedal>/fold<fold>/<model>/`
(`best.pt`, `history.csv`).

All models and folds of one pedal:

```bash
RUN=2026-12-26_15-00
for fold in 0 1 2 3 4; do
  for model in GB-C GB-F GB-R; do
    python train.py --pedal janray --model $model --fold $fold --device cuda:0 --run $RUN
  done
done
```

## 3. Test

Same arguments as the training:

```bash
python eval.py --pedal janray --model GB-R --fold 0 --device cuda:0 --run 2026-12-26_15-00
```

Writes `test.json` (ESR and MR-STFT over the test set) and `test_by_knob.csv` (per knob setting) to the run folder.

## Citation

TODO: cite. The paper is under review.

```bibtex
@misc{dalri2026modular,
  title   = {Modular and Generalized Gray-Box Architectures for Interpretable Parametric Analog Overdrive Modeling},
  author  = {Dal R{\'\i}, Francesco Ardan and Conci, Nicola},
  note    = {Under review},
  year    = {2026}
}
```
