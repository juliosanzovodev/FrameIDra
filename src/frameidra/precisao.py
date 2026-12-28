"""Localização ortogonal e leitura multiescala de painéis."""
import cv2 as cv
import numpy as np

from .layout import Leitor, Rastreador, alinhar


class Precisao(Rastreador):
    def __init__(self):
        super().__init__()
        self.lateral = Rastreador()
        self.id_atual = None
        self.serie = 0

    def observar(self, frame, tempo):
        rec, caixa = super().observar(frame, tempo)
        chave = (0, self.trilha)
        if rec is None:
            # O giro de 90° reaproveita a orientação 0/180 do detector.
            rec, pos = self.lateral.observar(cv.rotate(frame, cv.ROTATE_90_CLOCKWISE), tempo)
            if rec is None:
                self.id_atual = None
                return None, None
            x, y, r, b = pos
            h = frame.shape[0]
            caixa = y, h-b, b, h-x
            chave = (1, self.lateral.trilha)
        if chave != self.id_atual:
            self.serie += 1
        self.id_atual = chave
        return rec, caixa


class LeituraRapida(Leitor):
    def __init__(self, nomes):
        super().__init__(nomes, 'escala')
        self.mini = [[cv.resize(m, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
                      for m in grupo] for grupo in self.moldes]

    def __call__(self, rec):
        if len(self.nomes) < 2:
            return None
        h, w = rec.shape[:2]
        zona = rec[int(.58*h):int(.86*h), int(.09*w):int(.91*w)]
        if not zona.size:
            return None
        zona = cv.cvtColor(zona, cv.COLOR_BGR2GRAY)
        if np.ptp(zona) < 25:
            return None
        luz = cv.subtract(zona, cv.GaussianBlur(zona, (0, 0), max(2, w/35)))
        patch = cv.resize(alinhar(luz), (180, 100))
        mini = cv.resize(patch, (90, 50), interpolation=cv.INTER_AREA)
        scores = []
        for grupo, reduzidos in zip(self.moldes, self.mini):
            # Seleção grosseira e refinamento com os pixels originais.
            candidatos = [cv.minMaxLoc(cv.matchTemplate(mini, m, cv.TM_CCOEFF_NORMED))[1]
                          for m in reduzidos]
            indices = np.argsort(candidatos)[-4:]
            scores.append(max(cv.minMaxLoc(cv.matchTemplate(patch, grupo[i],
                                                              cv.TM_CCOEFF_NORMED))[1]
                              for i in indices))
        return self._decidir(np.asarray(scores))
