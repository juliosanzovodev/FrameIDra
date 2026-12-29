"""Detecção de painéis com faixa ciano e leitura de vocabulário fechado."""
import cv2 as cv
import numpy as np


class Rastreador:
    """Revalida a faixa em cada quadro, associando apenas alvos próximos."""
    def __init__(self):
        self.ultimo = None
        self.trilha = 0

    @staticmethod
    def _mascara(frame):
        h, w = frame.shape[:2]
        mini = cv.resize(frame[:h-h%2, :w-w%2], (w//2, h//2), interpolation=cv.INTER_NEAREST)
        hsv = cv.cvtColor(mini, cv.COLOR_BGR2HSV)
        return cv.inRange(hsv, (85, 110, 45), (110, 255, 255))

    def observar(self, frame, tempo):
        return self._associar(self._candidatos(frame, self._mascara(frame)), tempo)

    @staticmethod
    def _faixas(mask):
        contornos, arvore = cv.findContours(mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
        for indice, contorno in enumerate(contornos):
            # Considera faixas dentro de molduras, mas descarta buracos.
            if arvore[0, indice, 3] >= 0:
                continue
            x, y, largura, altura = (2*i for i in cv.boundingRect(contorno))
            if max(largura, altura) < 64:
                continue
            area = cv.contourArea(contorno)*4
            if area >= .24*largura*altura:
                yield x, y, largura, altura

    @staticmethod
    def _candidatos(frame, mask, faixas=None):
        h, w = frame.shape[:2]
        candidatos = []
        for x, y, largura, altura in (Rastreador._faixas(mask) if faixas is None else faixas):
            if largura < 64 or not .22 < altura/largura < .73:
                continue
            cx, cy = x+largura//2, y+altura//2
            a, b = round(.56*largura), round(.91*largura)
            if cx-a < 0 or cy-b < 0 or cx+a > w or cy+b > h:
                continue
            rec = frame[cy-b:cy+b, cx-a:cx+a]
            topo = rec[b//3:2*b//3, a//2:3*a//2].mean()
            base = rec[-2*b//3:-b//3, a//2:3*a//2].mean()
            if abs(topo-base) < 22:
                continue
            if topo < base:
                rec = cv.rotate(rec, cv.ROTATE_180)
            candidatos.append((rec, (cx-a, cy-b, cx+a, cy+b), cx, cy, largura))
        return candidatos

    def _associar(self, candidatos, tempo):
        if len(candidatos) != 1:
            self.ultimo = None
            return None, None
        rec, caixa, cx, cy, largura = candidatos[0]
        if self.ultimo:
            t, x, y, l = self.ultimo
            if not (0 < tempo-t <= .45 and .7 < largura/l < 1.4
                    and np.hypot(cx-x, cy-y) < .5*l):
                self.ultimo = None
        if self.ultimo is None:
            self.trilha += 1
        self.ultimo = tempo, cx, cy, largura
        return rec, caixa


def normalizar(mask):
    x, y, w, h = cv.boundingRect(mask)
    if w < 12 or h < 3:
        return None
    return cv.resize(mask[y:y+h, x:x+w], (160, 20), interpolation=cv.INTER_AREA)


def assinatura(mask, modo):
    a = mask.astype(np.float32)/255
    if modo == 'gradiente':
        a = cv.GaussianBlur(a, (5, 3), 1)
        a = np.concatenate([a, np.abs(np.diff(a, axis=1))], axis=1)
    a -= a.mean()
    return a.ravel() / max(np.linalg.norm(a), 1e-6)


def alinhar(zona):
    # Procura a inclinação que concentra os traços em uma única faixa.
    h, w = zona.shape
    melhor = None
    energia = -1
    for angulo in range(-15, 16, 3):
        matriz = cv.getRotationMatrix2D((w/2, h/2), angulo, 1)
        girada = cv.warpAffine(zona, matriz, (w, h))
        proj = girada.sum(axis=1, dtype=float)
        valor = np.dot(proj, proj)
        if valor > energia:
            energia, melhor = valor, girada
    return melhor


def renderizar(nome):
    from PIL import Image, ImageDraw, ImageFont
    fonte = ImageFont.truetype('LiberationSans-Regular.ttf', 40)
    imagem = Image.new('L', (int(fonte.getlength(nome))+10, 72))
    ImageDraw.Draw(imagem).text((3, 3), nome, font=fonte, fill=255)
    return np.asarray(imagem)


class Leitor:
    """Reconhecimento de linha inteira com vocabulário fechado e rejeição."""
    def __init__(self, nomes, modo='forma'):
        if modo not in ("forma", "gradiente", "alinhado", "escala", "letras"):
            raise ValueError("Modo de leitura desconhecido")
        self.modo = modo
        self.nomes = list(nomes)
        self.modelos = []
        self.moldes = []
        self.contrastes = {}
        for nome in self.nomes:
            mask = np.zeros((60, max(1, len(nome))*50), np.uint8)
            cv.putText(mask, nome, (2, 44), cv.FONT_HERSHEY_SIMPLEX, 1.5, 255, 3)
            if modo in ('alinhado', 'escala', 'letras'):
                mask = renderizar(nome)
            linha = normalizar(mask)
            if linha is None:
                raise ValueError('Nome sem glifos')
            if modo in ('escala', 'letras'):
                self.moldes.append([cv.resize(linha, (w, h), interpolation=cv.INTER_AREA)
                                    for w in range(104, 155, 5) for h in (12, 15, 18)])
            self.modelos.append(assinatura(linha, modo))

    def __call__(self, rec):
        if len(self.modelos) < 2:
            return None
        g = cv.cvtColor(rec, cv.COLOR_BGR2GRAY)
        h, w = g.shape
        zona = g[int(.58*h):int(.86*h), int(.09*w):int(.91*w)]
        if zona.size == 0 or np.ptp(zona) < 25:
            return None
        luz = cv.subtract(zona, cv.GaussianBlur(zona, (0, 0), max(2, w/35)))
        if self.modo in ('escala', 'letras'):
            patch = cv.resize(alinhar(luz), (180, 100))
            scores = np.array([max(cv.matchTemplate(patch, m, cv.TM_CCOEFF_NORMED).max()
                                   for m in grupo) for grupo in self.moldes])
            nome = self._decidir(scores)
            if self.modo == 'letras' and nome:
                grupo = self.moldes[self.nomes.index(nome)]
                if not self._confirmar(patch, grupo, nome):
                    return None
            return nome
        if self.modo == 'alinhado':
            luz = alinhar(luz)
        _, mask = cv.threshold(luz, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
        hist = np.count_nonzero(mask, axis=1)
        pico = int(hist.argmax())
        raio = max(4, round(.044*h))
        linha = normalizar(mask[max(0, pico-raio):pico+raio])
        if linha is None:
            return None
        vetor = assinatura(linha, self.modo)
        scores = np.array([v @ vetor for v in self.modelos])
        return self._decidir(scores)

    def _decidir(self, scores):
        i, j = scores.argsort()[-2:]
        if scores[j] >= .45 and scores[j]-scores[i] >= .10:
            return self.nomes[j]
        return None

    def _confirmar(self, patch, grupo, nome):
        # Desafia a hipótese com grafias ausentes do cadastro, na mesma janela.
        if nome not in self.contrastes:
            alternativas = []
            for i, original in enumerate(nome):
                if not original.isalpha():
                    continue
                for letra in 'abcdefghijklmnopqrstuvwxyz':
                    if letra == original.lower():
                        continue
                    nova = letra.upper() if original.isupper() else letra
                    texto = nome[:i] + nova + nome[i+1:]
                    alternativas.append(normalizar(renderizar(texto)))
            self.contrastes[nome] = alternativas
        melhor = -1
        for molde in grupo:
            mapa = cv.matchTemplate(patch, molde, cv.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv.minMaxLoc(mapa)
            if score > melhor:
                melhor = score
                h, w = molde.shape
                trecho = patch[y:y+h, x:x+w]
        for outra in self.contrastes[nome]:
            negativa = cv.resize(outra, trecho.shape[::-1], interpolation=cv.INTER_AREA)
            if cv.matchTemplate(trecho, negativa, cv.TM_CCOEFF_NORMED)[0, 0] >= melhor:
                return False
        return True
