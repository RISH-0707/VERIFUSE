PY ?= python
.PHONY: setup demo web data eval train test
setup:      ## install lite tier
	$(PY) -m pip install -r requirements.txt
demo:       ## run every shipped sample (add ARGS=-v for full explanations)
	$(PY) scripts/run_demo.py $(ARGS)
web:        ## start the web UI on http://127.0.0.1:7860
	$(PY) app/web.py
data:       ## regenerate the synthetic smoke-test set (deterministic, seed 7)
	$(PY) scripts/make_synthetic_data.py --n-per-class 80
train: data ## fit the fusion model -> models/fusion.joblib
	$(PY) scripts/train_fusion.py --train data/synthetic_train.csv --tag synthetic
eval: data  ## held-out metrics, confusion matrix, ablation -> results/synthetic/
	$(PY) scripts/evaluate.py --train data/synthetic_train.csv --test data/synthetic_test.csv --tag synthetic
test:
	$(PY) -m pytest -q
