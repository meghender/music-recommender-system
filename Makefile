.PHONY: help install demo data prepare train train-fast evaluate servepack pipeline app test lint docker deploy-check clean

PY := PYTHONPATH=$(PWD)/src python

help:
	@echo "make demo         synthetic data + full pipeline + servepack (small)"
	@echo "make pipeline     prepare -> train -> evaluate on data/ as-is"
	@echo "make train-fast   for LARGE real datasets: implicit-backed ALS"
	@echo "make servepack    build the small deploy-safe artifact subset"
	@echo "make app          run the Streamlit interface"
	@echo "make deploy-check report the size of what would be committed"
	@echo "make test         unit tests"

install:
	pip install -r requirements-dev.txt

data:
	$(PY) scripts/make_synthetic_data.py --n-songs 4000 --n-users 3000

prepare:
	$(PY) scripts/run_pipeline.py prepare

train:
	$(PY) scripts/run_pipeline.py train

# For real datasets with a large user base (tens of thousands+): skip the
# from-scratch pure-Python ALS loop and use the `implicit` library instead.
# Needs requirements-train.txt installed (`pip install -r requirements-train.txt`).
train-fast:
	$(PY) scripts/run_pipeline.py train --skip-als
	$(PY) scripts/train_als_implicit.py
	$(PY) scripts/build_collab_ann.py

evaluate:
	$(PY) scripts/run_pipeline.py evaluate

servepack:
	$(PY) scripts/make_servepack.py --n-users 5000

pipeline: prepare train evaluate servepack

demo: data pipeline
	@echo "Artifacts built. Run: make app"

app:
	PYTHONPATH=$(PWD)/src streamlit run app/app.py

test:
	PYTHONPATH=$(PWD)/src pytest tests/ -q

lint:
	ruff check src/ tests/ scripts/ app/

docker:
	docker build -t music-recommender-system:latest .

# Sanity check before `git push` — flags anything that would bloat the repo
# or blow past GitHub's 100MB hard limit on a single file.
deploy-check:
	@echo "Files that WOULD be committed (git ls-files, respecting .gitignore):"
	@git ls-files -o --exclude-standard --cached 2>/dev/null | \
		grep -E '^(data|artifacts|reports)/' | \
		xargs -I{} du -h {} 2>/dev/null | sort -rh | head -20 || true
	@echo ""
	@echo "Any single file above 100MB will be REJECTED by GitHub."
	@find data artifacts reports -type f -size +50M 2>/dev/null | \
		xargs -I{} echo "WARNING: {} is over 50MB" || true

clean:
	rm -rf artifacts/* reports/* data/*.parquet
