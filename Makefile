# One command per step. Override variables on the command line, e.g. make train FOLD=2 NAME=v2_384
DATA ?= rsna-2026-intracranial-aneurysm-detection
WORK ?= work
CACHE ?= cache
FOLD ?= 0
NAME ?= v2_final
EPOCHS ?= 15
# The configuration that produced the reported results (see README "Results"). Override to ablate.
TRAIN_FLAGS ?= --freeze-bn --hm-loss centernet --readout heatmap --patience 5
PY ?= .venv/bin/python

.PHONY: test inventory folds cache baseline train train-all score holdout benchmark figures

test:            ## unit tests (real-data tests need $(DATA) and, for some, $(CACHE))
	DATA_DIR=$(DATA) CACHE_DIR=$(CACHE) $(PY) -m pytest -q tests

inventory:       ## Phase 1 step 1
	$(PY) scripts/inventory.py --data-dir $(DATA) --out $(WORK)/inventory.csv

folds:           ## Phase 1 step 8 (once; refuses to overwrite)
	$(PY) scripts/make_folds.py --data-dir $(DATA) --out $(WORK)/folds.csv

cache:           ## Phase 1: one command rebuilds the cache
	$(PY) scripts/build_cache.py --data-dir $(DATA) --cache $(CACHE)

baseline:        ## Phase 0 gate: v1 with fixes, all folds
	$(PY) scripts/train_v1_baseline.py --data-dir $(DATA) --folds $(WORK)/folds.csv --fold all --memo $(WORK)/v1_memo \
		--epochs 15 --patience 5 --batch-size 2

train:           ## Phase 2/3: one command trains a fold
	$(PY) scripts/train_fold.py --data-dir $(DATA) --cache $(CACHE) --folds $(WORK)/folds.csv \
		--fold $(FOLD) --name $(NAME) --epochs $(EPOCHS) $(TRAIN_FLAGS)

train-all:       ## all 5 folds, one after another
	for f in 0 1 2 3 4; do $(MAKE) train FOLD=$$f || exit 1; done

score:           ## Phase 3: one command scores (v1 baseline vs a v2 run, out-of-fold)
	$(PY) scripts/evaluate.py --data-dir $(DATA) --inventory $(WORK)/inventory.csv \
		--run v1=runs/v1_fixed/fold*/oof.csv --run $(NAME)=runs/$(NAME)/fold*/oof.csv --out reports/$(NAME)

holdout:         ## Phase 3 gate: score the final model once on the held-out post-challenge series
	$(PY) scripts/predict_holdout.py --data-dir $(DATA) --cache $(CACHE) --folds $(WORK)/folds.csv \
		--checkpoints 'runs/$(NAME)/fold*/best.pth' --out runs/$(NAME)/holdout.csv
	$(PY) scripts/evaluate.py --data-dir $(DATA) --inventory $(WORK)/inventory.csv \
		--run $(NAME)=runs/$(NAME)/holdout.csv --out reports/$(NAME)_holdout \
		--title "Held-out post-challenge series (SITE_19-21)"

benchmark:       ## hardware budget: 50 steps at 256/320/384
	$(PY) scripts/benchmark.py --sizes 256 320 384 --steps 50

figures:         ## figures from the cache and runs
	$(PY) scripts/make_figures.py --data-dir $(DATA) --cache $(CACHE) --out figures
