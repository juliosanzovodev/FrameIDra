<div align="center">

# FrameIDra

**Visão computacional local para vídeo e texto**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-67ffe0?style=flat-square&labelColor=0b1523)
![OpenCV](https://img.shields.io/badge/OpenCV-4.6%2B-9bcaff?style=flat-square&labelColor=0b1523)
![Versão](https://img.shields.io/badge/versão-0.2.0-ffca72?style=flat-square&labelColor=0b1523)

[Instalação](#instalação) · [Painéis](#painéis-em-movimento) · [Tracking](#tracking) · [OCR](#ocr) · [API](#api) · [Demos](#reproduzir-as-demos)

![Painel sintético em movimento com os vértices detectados e o recorte calculado pela biblioteca](docs/rotation.gif)

</div>

A FrameIDra acompanha regiões de vídeo, localiza painéis com uma faixa ciano e reconhece linhas curtas de texto entre opções conhecidas. Tudo roda em CPU. Escolha o componente pelo que você já sabe sobre a imagem.

| Objetivo | Comece com | O que fornecer |
| --- | --- | --- |
| Encontrar e recortar um painel inclinado | [`Precisao`](#painéis-em-movimento) | Quadros e tempo em segundos |
| Acompanhar um objeto qualquer | [`Tracker`](#tracking) | Uma caixa inicial |
| Ler uma etiqueta | [`LineReader`](#ocr) | Uma linha isolada e as opções de texto |

## Instalação

Python 3.10 ou superior. O pacote usa NumPy, OpenCV headless e Pillow. Para os leitores de texto, instale a fonte **Liberation Sans** com o arquivo `LiberationSans-Regular.ttf` disponível ao Pillow.

```bash
git clone https://github.com/juliosanzovodev/FrameIDra.git
cd FrameIDra
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m unittest discover -s tests
```

No PowerShell, ative o ambiente com `.venv\Scripts\Activate.ps1`. Em Debian ou Ubuntu, a fonte pode ser instalada pelo pacote `fonts-liberation`.

## Painéis em movimento

O detector procura um topo claro, uma faixa ciano central e uma base azul escura. Ele testa as posições vertical e lateral, estima a inclinação pelo contorno da faixa e gira somente a região candidata. Cada quadro precisa trazer evidência visual nova.

```python
import cv2
import numpy as np
from frameidra import Precisao

detector = Precisao()
video = cv2.VideoCapture("paineis.mp4")
try:
    while True:
        ok, frame = video.read()
        if not ok:
            break
        t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
        crop, box = detector.observar(frame, t)
        if detector.vertices is not None:
            points = np.rint(detector.vertices).astype(np.int32)
            cv2.polylines(frame, [points], True, (224, 255, 103), 2)
        if crop is not None:
            print(detector.serie, box, crop.shape)
        elif detector.parcial is not None:
            print("Painel cortado pela borda", detector.parcial)
finally:
    video.release()
```

![O painel passa pelas bordas, desaparece atrás de uma faixa e volta ao campo de visão](docs/visibility.gif)

| Estado na demo | Saída de `observar` | Geometria |
| --- | --- | --- |
| 🟢 `LOCKED` | Recorte orientado e caixa | Quatro vértices |
| 🟡 `PARTIAL` | `(None, None)` | Caixa visível em `parcial`. Os vértices estimados podem sair da imagem |
| 🔴 `SEARCH` | `(None, None)` | Sem alvo único validado |

As duas animações usam painéis sintéticos. Os estados, contornos e recortes vêm da API em cada quadro. Uma oclusão interna pode ainda deixar um recorte disponível se o padrão permanecer visível. O detector não reconstrói texto escondido. Desfoque, reflexos e desenhos com as mesmas cores podem provocar perdas ou confusões.

## Tracking

![FrameIDra acompanha a ponta de um foguete durante a subida, com ampliação da região e correlação por quadro.](docs/tracking.gif)

*CRS-22 · 5 segundos · 60 quadros.* A caixa inicial é manual. A partir dela, o rastreador calcula a posição em cada quadro a 960 × 540. A janela à direita mostra a região correspondente na fonte 4K. O valor exibido é a correlação visual com a referência inicial.


Escolha uma região com textura ou contraste. A cada atualização, o rastreador procura a aparência original perto da última posição válida. Se o alvo desaparecer, a última posição permanece como centro da busca.

```python
import cv2
from frameidra import Tracker

cap = cv2.VideoCapture("clip.mp4")
try:
    ok, first = cap.read()
    if not ok:
        raise ValueError("Não foi possível abrir o vídeo")

    # Ajuste a caixa ao primeiro quadro do seu vídeo.
    tracker = Tracker(first, (482, 222, 497, 245), radius=20)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        match = tracker.update(frame)
        if match is not None:
            print(match.box, round(match.score, 3))
finally:
    cap.release()
```

`radius` limita o deslocamento pesquisado em pixels por eixo. `threshold` define a correlação mínima, por padrão 0,65. A caixa mantém dimensões fixas. Mudanças fortes de escala, rotação, oclusão ou objetos visualmente semelhantes podem causar perdas ou trocas de alvo.

## OCR

![Leitor reconhece três etiquetas sintéticas e exibe cada resultado ao lado da entrada.](docs/ocr.gif)

O leitor recebe o recorte de uma linha e compara os traços com modelos renderizados a partir das opções fornecidas. A demonstração usa etiquetas sintéticas na mesma família tipográfica dos modelos. A varredura é ilustrativa e não mede latência.

```python
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from frameidra import LineReader

reader = LineReader(["ORBIT 07", "VECTOR 24", "NOVA 18"])
label = Image.new("L", (330, 82), 245)
font = ImageFont.truetype("LiberationSans-Regular.ttf", 48)
ImageDraw.Draw(label).text((165, 41), "NOVA 18", anchor="mm", fill=15, font=font)

print(reader.read(np.asarray(label)))  # NOVA 18
```

Use fundo uniforme, bom contraste e uma linha sem elementos vizinhos. O leitor retorna `None` quando a melhor opção fica abaixo do limiar ou perto demais da segunda. **Textos desconhecidos podem ser confundidos com alternativas parecidas.** O resultado é uma hipótese visual. A biblioteca não transcreve texto livre e não deve decidir sozinha em aplicações críticas.

## API

| Componente | Entrada | Resultado |
| --- | --- | --- |
| `Tracker(frame, box).update(frame)` | Imagens de mesmo tamanho | `Match(box, score)` ou `None` |
| `LineReader(labels).read(crop)` | Linha isolada e duas ou mais opções | Texto ou `None` |
| `Rastreador().observar(frame, t)` | Painel com faixa ciano central e contraste vertical | Recorte e caixa ou `(None, None)` |
| `Precisao().observar(frame, t)` | Painel claro com faixa ciano e base azul | Recorte orientado e caixa ou `(None, None)` |
| `Leitor(labels, modo="escala")(crop)` | Painel com texto entre 58% e 86% da altura | Melhor hipótese ou `None` |
| `LeituraRapida(labels)(crop)` | Mesmo painel, com seleção de escalas em baixa resolução | Melhor hipótese ou `None` |

Imagens são arrays NumPy `uint8` em BGR. `Tracker` e `LineReader` também aceitam tons de cinza. Caixas seguem `(x1, y1, x2, y2)` com limites finais exclusivos. Use uma instância por sequência e tempo monotônico em segundos para `t`. O custo dos leitores cresce com o vocabulário. A correlação não é uma probabilidade calibrada.

## Reproduzir as demos

Com o pacote instalado, execute os comandos abaixo na raiz do repositório. As demos de painéis usam DejaVu Sans e DejaVu Sans Mono e dispensam downloads de vídeos.

```bash
python examples/panels.py
python -m unittest discover -s tests
```

### Foguete e etiquetas


O script [examples/gallery.py](examples/gallery.py) usa a biblioteca instalada, FFmpeg para preparar os quadros e as fontes Liberation Sans, DejaVu Sans e DejaVu Sans Mono. Salve o [vídeo original no Wikimedia Commons](https://commons.wikimedia.org/wiki/File:SpaceX_CRS-22_Isolated_Launch_Views_-_4K.webm) como `launch.webm`.

```bash
mkdir -p build/frames build/detail
ffmpeg -ss 148 -i launch.webm -t 5 -an -vf 'fps=12,scale=960:540' -q:v 2 build/frames/%03d.jpg
ffmpeg -ss 148 -i launch.webm -t 5 -an -vf 'fps=12,crop=640:720:1600:480' -q:v 2 build/detail/%03d.jpg
python examples/gallery.py build/frames
```

**Crédito do vídeo** · NASA / Amber Jean Watson, *SpaceX CRS-22 Isolated Launch Views – 4K*, 2021. Material identificado como domínio público nos EUA na página da fonte. Trecho sem áudio, recortado, redimensionado e anotado com gráficos da FrameIDra. A NASA não endossa esta biblioteca.
