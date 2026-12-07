# Face Generator API
Face Generator API built with Python using StyleGAN2.

## Setup
1. Install `virtualenv` to keep all your dependencies in one place.
```bash
apt-get install virtualenv
```
2. Create a virtual environment in this folder (`api`) and activate it
```bash
virtualenv venv --python=python3.6
source venv/bin/activate
```

3. Install the dependencies
```bash
pip install -r requirements.txt
```

4. Check hardware requirements are OK
```bash
python cli.py
```

## Run
```bash
./run.sh
```

`run.sh` runs the API from this folder, wherever it's called from, with the `gunicorn` of `venv` (or `~/venv`)
if there is one. The API listens on port 5000.

Generated images are saved to `results/`, and the faces you save to `src/persistance/ZS.db`. Set `FACEGEN_DB_DIR`
to keep the database somewhere else.

When you are done executing the API, deactivate the `virtualenv` running
```bash
deactivate
```

## Tests
`tests/` checks the endpoints against a fake StyleGAN2 network, so it doesn't need TensorFlow, torch, dlib or a GPU:
only the web part of `requirements.txt` (Flask and its dependencies, numpy, scipy, Pillow and tqdm) and pytest.
CI runs it on Python 3.6 (see `.github/workflows/ci.yml`).
```bash
python -m pytest tests
```
