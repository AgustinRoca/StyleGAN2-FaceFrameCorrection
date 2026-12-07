import base64
import io
import json
import struct
import types

import numpy as np
import pytest
from PIL import Image

FEATURES = {name: '' for name in [
    'ageAmount', 'eyeDistanceAmount', 'eyeEyebrowDistanceAmount', 'eyeRatioAmount', 'eyesOpenAmount', 'genderAmount',
    'lipRatioAmount', 'mouthOpenAmount', 'mouthRatioAmount', 'noseMouthDistanceAmount', 'noseRatioAmount',
    'noseTipAmount', 'pitchAmount', 'rollAmount', 'smileAmount', 'yawAmount']}
UNKNOWN_ID = 999999


def random_z(seed):
    return np.random.RandomState(seed).randn(1, 18, 512)


def save(client, z):
    """Saves z the way the webapp does (comma-separated numbers) and returns the response"""
    return client.post('/save', data={'z': ','.join(repr(float(x)) for x in np.ravel(z))})


def saved_id(client, z):
    response = save(client, z)
    assert response.status_code == 200
    return json.loads(response.data)['id']


def as_data_url(img):
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def with_orientation(img, orientation):
    """img as a JPEG whose EXIF says it has to be rotated (6: 90 degrees clockwise)"""
    tiff = (struct.pack('<2sHI', b'II', 42, 8) + struct.pack('<H', 1)
            + struct.pack('<HHIHH', 0x0112, 3, 1, orientation, 0) + struct.pack('<I', 0))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', exif=b'Exif\x00\x00' + tiff)
    buf.seek(0)
    return Image.open(buf)


def test_hello(client):
    assert client.get('/hello').status_code == 200


def test_random_faces(client):
    response = client.post('/faces', data={'amount': 2})
    assert response.status_code == 200
    data = json.loads(response.data)
    assert len(data['imgs_bytes']) == 2
    assert np.array(data['zs']).shape == (2, 1, 18, 512)


def test_save_returns_the_new_id(client):
    first = saved_id(client, random_z(1))
    assert saved_id(client, random_z(2)) == first + 1


def test_saving_a_face_again_returns_its_id(client):
    z = random_z(3)
    id = saved_id(client, z)
    assert saved_id(client, z) == id


@pytest.mark.parametrize('z', ['0', 'null', '', '1,2,abc'])
def test_save_rejects_anything_but_18x512_numbers(client, z):
    response = client.post('/save', data={'z': z})
    assert response.status_code == 400


def test_search_finds_a_saved_face(client):
    id = saved_id(client, random_z(4))
    response = client.get('/faces?id1={0}&id2={0}'.format(id))
    assert response.status_code == 200
    assert json.loads(response.data)['ids'] == [id]


def test_transition_goes_from_the_first_face_to_the_second(client):
    z1, z2 = random_z(5), random_z(6)
    id1, id2 = saved_id(client, z1), saved_id(client, z2)
    response = client.post('/transition', data={'id1': id1, 'id2': id2, 'amount': 5})
    assert response.status_code == 200
    zs = json.loads(response.data)['zs']
    assert len(zs) == 5
    assert np.array_equal(zs[0], z1)
    assert np.array_equal(zs[-1], z2)
    # Saving the first frame gives back the first face
    assert saved_id(client, zs[0]) == id1


def test_features_at_zero_give_back_the_same_face(client):
    z = random_z(7)
    id = saved_id(client, z)
    response = client.post('/features', data=dict(FEATURES, id=id))
    assert response.status_code == 200
    assert saved_id(client, json.loads(response.data)['z']) == id


def test_style_mixing(client):
    id1, id2 = saved_id(client, random_z(8)), saved_id(client, random_z(9))
    response = client.post('/interchange', data={'id1': id1, 'id2': id2})
    assert response.status_code == 200
    assert len(json.loads(response.data)['zs']) == 2


@pytest.mark.parametrize('url, data', [
    ('/transition', {'id1': UNKNOWN_ID, 'id2': UNKNOWN_ID, 'amount': 3}),
    ('/interchange', {'id1': UNKNOWN_ID, 'id2': UNKNOWN_ID}),
    ('/features', dict(FEATURES, id=UNKNOWN_ID)),
])
def test_unknown_id_is_a_404(client, url, data):
    response = client.post(url, data=data)
    assert response.status_code == 404
    assert json.loads(response.data)['message'] == 'No face with id {}'.format(UNKNOWN_ID)


def test_photo_without_a_face_is_a_400(client, fresh_detector):
    photo = Image.new('RGBA', (32, 24), (200, 150, 100, 128))
    response = client.post('/latentspace', data={'file': as_data_url(photo)})
    assert response.status_code == 400
    assert json.loads(response.data)['message'] == 'No face found'
    # dlib only takes 8-bit RGB or grayscale, so the transparency is dropped
    image = fresh_detector.images[-1]
    assert image.shape == (24, 32, 3) and image.dtype == np.uint8


def test_photo_is_turned_upright_before_looking_for_a_face(fresh_detector):
    from src.generator.align_face import align_face
    assert align_face(with_orientation(Image.new('RGB', (40, 20)), 6)) is None
    assert fresh_detector.images[-1].shape == (40, 20, 3)


class FakeRect:
    def left(self): return 0
    def top(self): return 0
    def right(self): return 120
    def bottom(self): return 120


class FakeShape:
    def __init__(self, landmarks):
        self.points = [types.SimpleNamespace(x=int(x), y=int(y)) for x, y in landmarks]

    def parts(self):
        return self.points

    def part(self, i):
        return self.points[i]


def test_grayscale_photo_is_aligned(fresh_detector, monkeypatch):
    import src.generator.align_face as align
    landmarks = np.full((68, 2), 60)
    landmarks[36:42] = (40, 50)  # left eye
    landmarks[42:48] = (80, 50)  # right eye
    landmarks[48] = (45, 90)  # mouth corners
    landmarks[54] = (75, 90)
    fresh_detector.faces = [FakeRect()]
    monkeypatch.setattr(align, '_predictor', lambda img, rect: FakeShape(landmarks))
    # The face reaches the edges, so the image gets padded, which needs 3 channels
    result = align.align_face(Image.new('L', (120, 120), 128))
    assert result.size == (1024, 1024) and result.mode == 'RGB'
