#!/bin/bash
set -e
source venv312/bin/activate
python -m src.preprocessing.prepare_dataset --max-samples 300
pytest -q
