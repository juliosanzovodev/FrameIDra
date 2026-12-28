import unittest

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from frameidra import LineReader, Tracker, Leitor, Precisao, LeituraRapida


class PublicAPI(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((100, 160, 3), np.uint8)
        cv.circle(self.frame, (30, 35), 10, (100, 240, 255), -1)

    def test_tracking_and_recovery(self):
        tracker = Tracker(self.frame, (15, 20, 45, 50))
        self.assertIsNone(tracker.update(np.zeros_like(self.frame)))
        result = tracker.update(np.roll(self.frame, 12, axis=1))
        self.assertEqual(result.box, (27, 20, 57, 50))
        self.assertGreater(result.score, .99)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            Tracker(self.frame, (0, 0, 5, 5))
        with self.assertRaises(ValueError):
            Tracker(self.frame, (-1, 0, 50, 50))
        with self.assertRaises(ValueError):
            LineReader(['X', 'X'])
        with self.assertRaises(ValueError):
            Leitor(['X', 'Y'], 'invalid')

    def test_line(self):
        reader = LineReader(['ORBIT 07', 'NOVA 18'])
        image = Image.new('L', (300, 80), 255)
        font = ImageFont.truetype('LiberationSans-Regular.ttf', 48)
        ImageDraw.Draw(image).text((10, 5), 'ORBIT 07', font=font, fill=0)
        crop = np.asarray(image)
        self.assertEqual(reader.read(crop), 'ORBIT 07')
        self.assertEqual(reader.read(255-crop), 'ORBIT 07')
        self.assertIsNone(reader.read(np.zeros_like(crop)))

    def test_layout(self):
        self.assertEqual(Precisao().observar(self.frame, 0), (None, None))
        reader = LeituraRapida(iter(['ORBIT 07', 'NOVA 18']))
        self.assertEqual(len(reader.moldes), 2)
        self.assertIsNone(reader(np.zeros_like(self.frame)))
