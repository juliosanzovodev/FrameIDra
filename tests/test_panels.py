import unittest

import cv2 as cv
import numpy as np

from frameidra.precisao import Precisao


def cena(angulo=0, centro=(250, 160), topo=(200, 200, 200)):
    imagem = np.zeros((182, 112, 3), np.uint8)
    imagem[:90] = topo
    imagem[90:] = (80, 30, 20)
    imagem[74:108, 6:106] = (190, 150, 12)
    matriz = cv.getRotationMatrix2D((56, 91), angulo, 1)
    matriz[:, 2] += (centro[0]-56, centro[1]-91)
    return cv.warpAffine(imagem, matriz, (500, 320))


class Paineis(unittest.TestCase):
    def test_giro_em_movimento(self):
        t = Precisao()
        for i, angulo in enumerate([32, 38, 45, 52, 61]):
            centro = (155+24*i, 160)
            frame = cv.GaussianBlur(cena(angulo, centro), (5, 5), 1)
            rec, caixa = t.observar(frame, i/30)
            self.assertIsNotNone(caixa, angulo)
            self.assertGreater(rec[:40].mean(), rec[-40:].mean())
            np.testing.assert_allclose(t.vertices.mean(0), centro, atol=3)
            self.assertEqual(t.serie, 1)

    def test_parcial_e_perda(self):
        t = Precisao()
        t.observar(cena(), 0)
        self.assertEqual(t.observar(cena(0, (250, 65)), .03), (None, None))
        self.assertIsNotNone(t.parcial)
        self.assertIsNotNone(t.vertices)
        self.assertEqual(t.observar(np.zeros_like(cena()), .06), (None, None))
        self.assertIsNone(t.vertices)
        self.assertIsNone(t.parcial)
        t.observar(cena(), .09)
        self.assertEqual(t.serie, 2)

    def test_contraste_colorido_e_dois_alvos(self):
        t = Precisao()
        self.assertIsNone(t.observar(cena(45, topo=(105, 130, 168)), 0)[0])
        self.assertIsNone(t.vertices)
        dois = np.maximum(cena(40, (125, 160)), cena(0, (375, 160)))
        self.assertEqual(t.observar(dois, .1), (None, None))
        self.assertIsNone(t.vertices)
