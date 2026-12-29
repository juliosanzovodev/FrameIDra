"""Localização de painéis e leitura multiescala."""
import cv2 as cv
import numpy as np

from .layout import Leitor, Rastreador, alinhar


def _aparencia(recorte, *, topo_adaptativo=False, exigir_faixa=False):
    """Confere a distribuição vertical de branco e azul no painel."""
    if recorte is None or recorte.size == 0:
        return False
    hsv = cv.cvtColor(recorte, cv.COLOR_BGR2HSV)
    altura = hsv.shape[0]
    topo = hsv[int(altura*.12):int(altura*.42)]
    meio = hsv[int(altura*.40):int(altura*.68)]
    base = hsv[int(altura*.63):int(altura*.94)]
    if not topo.size or not base.size:
        return False
    limite = 135
    if topo_adaptativo:
        limite = max(70, min(135, float(np.percentile(base[:, :, 2], 65)) + 14))
    branco = ((topo[:, :, 1] < 110) & (topo[:, :, 2] > limite)).mean()
    azul = ((base[:, :, 0] >= 95) & (base[:, :, 0] <= 145) &
            (base[:, :, 1] > 35) & (base[:, :, 2] < 220)).mean()
    faixa = ((meio[:, :, 0] >= 80) & (meio[:, :, 0] <= 108) &
             (meio[:, :, 1] > 90) & (meio[:, :, 2] > 90))
    if exigir_faixa:
        # Uma borda fina ou uma faixa perpendicular não atravessa o cartão
        # com espessura suficiente na maioria das colunas.
        if (faixa.sum(axis=0) >= .05 * altura).mean() < .70:
            return False
    ciano = faixa.mean()
    # No painel, o topo claro contrasta com a base azul escura. O logo ciano
    # de uma camiseta azul satisfaz as três máscaras acima, mas não esse
    # contraste entre regiões. A comparação relativa tolera luz diferente.
    brilho = float(topo[:, :, 2].mean() - base[:, :, 2].mean())
    saturacao = float(base[:, :, 1].mean() - topo[:, :, 1].mean())
    return (branco > .30 and azul > .30 and ciano > .10
            and brilho > 25 and saturacao > 15)


class Precisao(Rastreador):
    """Localiza um painel por quadro. Um painel cortado só fornece geometria."""
    def __init__(self):
        super().__init__()
        self.serie = 0
        self.vertices = None
        self.parcial = None
        self.angulo = 0.

    @staticmethod
    def _inclinado(frame, contorno, validos):
        (x, y), (u, v), graus = cv.minAreaRect(contorno)
        if v > u:
            u, v = v, u
            graus -= 90
        if u < 30 or not .14*u < v < .62*u or cv.contourArea(contorno) < .36*u*v:
            return
        h, w = frame.shape[:2]
        cx, cy = 2*x+1, 2*y+1
        largura = 2*(u+1)
        # O caminho ortogonal já validou esta mesma faixa.
        for outro, _, _ in validos:
            if np.hypot(cx-outro[2], cy-outro[3]) < .35*min(largura, outro[4]):
                return
        a, b = round(.56*largura), round(.91*largura)
        if 2*b > max(h, w):
            return
        matriz = cv.getRotationMatrix2D((cx, cy), graus, 1.)
        matriz[:, 2] += (a-cx, b-cy)
        pontos = np.float32([[0, 0], [2*a, 0], [2*a, 2*b], [0, 2*b]])
        vertices = cv.transform(pontos[None], cv.invertAffineTransform(matriz))[0]
        minimo, maximo = vertices.min(0), vertices.max(0)
        parcial = (minimo < 0).any() or (maximo > (w, h)).any()
        if parcial:
            area, _ = cv.intersectConvexConvex(vertices, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
            if area < .68 * 4*a*b:
                return
        rec = cv.warpAffine(frame, matriz, (2*a, 2*b))
        if rec[:b].mean() < rec[b:].mean():
            rec = cv.rotate(rec, cv.ROTATE_180)
            vertices = np.roll(vertices, 2, axis=0)
        # Pele sobre um desenho azul também cria contraste. Exigir papel
        # claro e pouco saturado na área superior da hipótese rotacionada.
        topo = cv.cvtColor(rec[b//4:4*b//5], cv.COLOR_BGR2HSV)
        if ((topo[:, :, 1] < 75) & (topo[:, :, 2] > 70)).mean() < .25:
            return
        if not _aparencia(rec, topo_adaptativo=True, exigir_faixa=True):
            return
        caixa = (*np.maximum(0, np.floor(minimo)).astype(int).tolist(),
                 *np.minimum((w, h), np.ceil(maximo)).astype(int).tolist())
        return (None if parcial else rec, caixa, cx, cy, largura), vertices, graus

    def observar(self, frame, tempo):
        self.vertices = self.parcial = None
        self.angulo = 0.
        mask = self._mascara(frame)
        faixas = list(self._faixas(mask))
        diretos = self._candidatos(frame, mask, faixas)
        giradas = ((2*mask.shape[0]-y-h, x, h, w) for x, y, w, h in faixas)
        laterais = self._candidatos(np.rot90(frame, -1), mask, giradas)
        validos = []
        for lateral, grupo in enumerate((diretos, laterais)):
            for rec, caixa, cx, cy, largura in grupo:
                rec = np.ascontiguousarray(rec)
                if not _aparencia(rec, topo_adaptativo=True, exigir_faixa=True):
                    continue
                x, y, r, b = caixa
                if lateral:
                    h = frame.shape[0]
                    x, y, r, b = y, h-r, b, h-x
                    cx, cy = cy, h-cx
                vertices = np.float32([[x, y], [r, y], [r, b], [x, b]])
                validos.append(((rec, (x, y, r, b), cx, cy, largura), vertices, 90*lateral))
        # Remove traços finos e reconecta pequenas falhas na faixa em movimento.
        limpa = cv.morphologyEx(mask, cv.MORPH_OPEN, None)
        limpa = cv.morphologyEx(limpa, cv.MORPH_CLOSE, None)
        for c in cv.findContours(limpa, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            if cv.contourArea(c) < 110:
                continue
            item = self._inclinado(frame, c, validos)
            if item is not None:
                validos.append(item)
        if len(validos) != 1:
            self.ultimo = None
            return None, None
        candidato, self.vertices, self.angulo = validos[0]
        if candidato[0] is None:
            self.ultimo = None
            self.parcial = candidato[1]
            return None, None
        resultado = self._associar([candidato], tempo)
        self.serie = self.trilha
        return resultado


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
