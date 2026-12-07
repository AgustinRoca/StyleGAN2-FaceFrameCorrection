"""Runs the Flask app against a fake StyleGAN2 network.

TensorFlow 1.14, torch and dlib aren't installed for the tests, so the modules that need them are replaced by stubs
before the app is imported. The tests check the API's behavior, not the generated images.
"""
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module
    parent, _, child = name.rpartition('.')
    if parent in sys.modules:
        setattr(sys.modules[parent], child, module)
    return module


class EasyDict(dict):
    def __getattr__(self, name):
        return self[name]

    def __setattr__(self, name, value):
        self[name] = value


class FakeDetector:
    """Stands in for dlib's face detector: keeps the images it gets and finds the faces in `faces`."""

    def __init__(self):
        self.images = []
        self.faces = []

    def __call__(self, img, upsample):
        self.images.append(img)
        return self.faces


detector = FakeDetector()

stub('dnnlib', EasyDict=EasyDict)
stub('dnnlib.tflib', convert_images_to_uint8=None)
stub('src.stylegan2')
stub('src.stylegan2.pretrained_networks')
stub('src.stylegan2.dataset_tool')
stub('src.stylegan2.epoching_custom_run_projector')
stub('src.face_frame', face_frame_correction=None)
stub('dlib', get_frontal_face_detector=lambda: detector, shape_predictor=None)


class FakeNetwork:
    def __init__(self, run):
        self.run = run


class FakeGs:
    """Mapping copies z to the 18 layers; synthesis makes an 8x8 image whose gray level follows the latent's mean."""
    input_shape = [None, 512]

    def __init__(self):
        self.components = types.SimpleNamespace(
            mapping=FakeNetwork(lambda z, labels: np.repeat(z[:, np.newaxis, :], 18, axis=1)),
            synthesis=FakeNetwork(self.synthesize))

    @staticmethod
    def synthesize(dlatents, **kwargs):
        value = np.uint8(np.clip(128 + 100 * np.mean(dlatents), 0, 255))
        return np.full((dlatents.shape[0], 8, 8, 3), value, dtype=np.uint8)


@pytest.fixture(scope='session')
def app():
    os.environ['FACEGEN_DB_DIR'] = tempfile.mkdtemp()
    from src.generator.generator import Generator
    Generator.load_model = lambda self: (FakeGs(), [], {})
    from src.service.app import app
    app.config['TESTING'] = True
    return app


@pytest.fixture(autouse=True)
def fresh_detector():
    detector.images = []
    detector.faces = []
    return detector


@pytest.fixture
def client(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the photo projection writes its folders to the working directory
    return app.test_client()
