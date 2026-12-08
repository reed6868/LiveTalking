"""A crop box that reaches past the frame must not drop the pasted face (G7).

mask_coords.pkl holds crop boxes that extend beyond the frame, so the body slice
is clipped while the saved mask is not. get_image_blending must clamp the crop
box to the image and crop the mask by the same offsets; a box already inside the
frame must stay byte-identical to the unclamped path.
"""

import random
import unittest

import cv2
import numpy as np

from avatars.musetalk.myutil import get_image_blending


def unclamped_blend(image, face, face_box, mask_array, crop_box):
    """The pre-fix body, kept as the reference for boxes inside the frame."""
    body = image.copy()
    x, y, x1, y1 = face_box
    x_s, y_s, x_e, y_e = crop_box
    face_large = body[y_s:y_e, x_s:x_e].copy()
    face_large[y - y_s:y1 - y_s, x - x_s:x1 - x_s] = face
    mask_image = cv2.cvtColor(mask_array, cv2.COLOR_BGR2GRAY)
    mask_image = (mask_image / 255).astype(np.float32)
    body[y_s:y_e, x_s:x_e] = cv2.blendLinear(face_large, body[y_s:y_e, x_s:x_e],
                                             mask_image, 1 - mask_image)
    return body


def make_case(rng, reach_past_edge):
    h, w = rng.randint(30, 120), rng.randint(30, 120)
    pixels = np.random.default_rng(rng.randrange(1 << 30))
    image = pixels.integers(0, 256, (h, w, 3), dtype=np.uint8)
    fw, fh = rng.randint(4, 20), rng.randint(4, 20)
    x, y = rng.randint(0, w - fw), rng.randint(0, h - fh)
    face_box = (x, y, x + fw, y + fh)
    face = pixels.integers(0, 256, (fh, fw, 3), dtype=np.uint8)
    # the crop box always contains the face box
    if reach_past_edge:
        x_s, y_s = rng.randint(x - 12, x), rng.randint(y - 12, y)
        x_e, y_e = rng.randint(x + fw, w + 12), rng.randint(y + fh, h + 12)
    else:
        x_s, y_s = rng.randint(0, x), rng.randint(0, y)
        x_e, y_e = rng.randint(x + fw, w), rng.randint(y + fh, h)
    mask = pixels.integers(0, 256, (y_e - y_s, x_e - x_s, 3), dtype=np.uint8)
    return image, face, face_box, mask, (x_s, y_s, x_e, y_e)


class BlendCropTestCase(unittest.TestCase):
    def test_crop_past_the_edge_keeps_the_paste(self):
        rng = random.Random(0)
        for _ in range(200):
            image, face, face_box, mask, crop_box = make_case(rng, True)
            before = image.copy()
            out = get_image_blending(image, face, face_box, mask, crop_box)
            self.assertEqual(out.shape, before.shape)
            x_s, y_s, x_e, y_e = crop_box
            h, w = before.shape[:2]
            outside = np.ones((h, w), dtype=bool)
            outside[max(y_s, 0):min(y_e, h), max(x_s, 0):min(x_e, w)] = False
            np.testing.assert_array_equal(out[outside], before[outside])

    def test_crop_inside_the_frame_is_unchanged(self):
        rng = random.Random(1)
        for _ in range(100):
            image, face, face_box, mask, crop_box = make_case(rng, False)
            out = get_image_blending(image.copy(), face, face_box, mask, crop_box)
            want = unclamped_blend(image, face, face_box, mask, crop_box)
            np.testing.assert_array_equal(out, want)


if __name__ == "__main__":
    unittest.main()
