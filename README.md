# FrameIDra

> Acompanhe um objeto em vídeo, encontre painéis inclinados e leia etiquetas em Python.

![Versão 0.2.0](https://img.shields.io/badge/vers%C3%A3o-0.2.0-8A63D2?style=for-the-badge)
![Python 3.10 ou superior](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV 4.6 ou superior](https://img.shields.io/badge/OpenCV-4.6%2B-4169E1?style=for-the-badge&logo=opencv&logoColor=white)

**FrameIDra** é uma biblioteca de visão computacional que processa imagens e vídeos localmente em CPU. Você pode acompanhar uma região escolhida no primeiro quadro, detectar painéis pelo padrão visual ou reconhecer uma linha de texto entre opções conhecidas.

> **Estado atual** · O rastreador usa uma caixa inicial de tamanho fixo. O detector procura painéis com faixa ciano. O OCR trabalha com vocabulário fechado.

## Prévia do fluxo

![Rastreamento da ponta do foguete CRS-22 durante a subida, com correlação e detalhe ampliado](docs/tracking.gif)

Na decolagem da missão CRS-22, a caixa inicial marca a ponta do foguete. Nos 60 quadros da demonstração, o `Tracker` compara a região com a referência inicial. O detalhe à direita usa a gravação em 4K. A correlação mede semelhança visual.

## O que a biblioteca resolve

| Quando você tem… | Use | O que recebe |
| --- | --- | --- |
| Uma região escolhida no primeiro quadro | [`Tracker`](#acompanhe-um-objeto) | Posição e correlação ao longo do vídeo |
| Um painel que muda de orientação | [`Precisao`](#localize-um-painel-inclinado) | Contorno e recorte orientado quando disponível |
| Uma etiqueta com valores conhecidos | [`LineReader`](#leia-uma-etiqueta) | A opção mais próxima ou `None` |

## Execute localmente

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

## Acompanhe um objeto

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

## Localize um painel inclinado

O detector procura um topo claro, uma faixa ciano central e uma base azul escura. Ele testa as posições vertical e lateral, estima a inclinação pelo contorno da faixa e gira somente a região candidata. Cada quadro precisa trazer evidência visual nova.

![Painel sintético em rotação com o recorte orientado ao lado](docs/rotation.gif)

<details>
<summary>Ver exemplo em Python com desenho do contorno</summary>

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

</details>

### Quando o painel sai de cena

![O painel passa pelas bordas, desaparece atrás de uma faixa e volta ao campo de visão](docs/visibility.gif)

| Estado na demo | Saída de `observar` | Geometria |
| --- | --- | --- |
| Localizado | Recorte orientado e caixa | Quatro vértices |
| Parcial | `(None, None)` | Caixa visível em `parcial`. Os vértices estimados podem sair da imagem |
| Em busca | `(None, None)` | Sem alvo único validado |

As duas animações usam painéis sintéticos. Os estados, contornos e recortes vêm da API em cada quadro. Uma oclusão interna pode ainda deixar um recorte disponível se o padrão permanecer visível. O detector não reconstrói texto escondido. Desfoque, reflexos e desenhos com as mesmas cores podem provocar perdas ou confusões.

## Leia uma etiqueta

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

## Reproduza as demonstrações

<details>
<summary>Gerar os quatro GIFs com Python e FFmpeg</summary>

Com o pacote instalado, execute os comandos abaixo na raiz do repositório. As animações usam Liberation Sans Regular e Bold e DejaVu Sans Mono. Os painéis e as etiquetas são sintéticos e dispensam o download de vídeos.

```bash
python examples/panels.py
python examples/gallery.py
python -m unittest discover -s tests
```

**Rastreamento do foguete**


O script [examples/gallery.py](examples/gallery.py) usa a biblioteca instalada. Use o FFmpeg para preparar os quadros da decolagem. Salve o [vídeo original no Wikimedia Commons](https://commons.wikimedia.org/wiki/File:SpaceX_CRS-22_Isolated_Launch_Views_-_4K.webm) como `launch.webm`.

```bash
mkdir -p build/frames build/detail
ffmpeg -ss 148 -i launch.webm -t 5 -an -vf 'fps=12,scale=960:540' -q:v 2 build/frames/%03d.jpg
ffmpeg -ss 148 -i launch.webm -t 5 -an -vf 'fps=12,crop=640:720:1600:480' -q:v 2 build/detail/%03d.jpg
python examples/gallery.py build/frames
```

**Crédito do vídeo** · NASA / Amber Jean Watson, *SpaceX CRS-22 Isolated Launch Views – 4K*, 2021. Material identificado como domínio público nos EUA na página da fonte. Trecho sem áudio, recortado, redimensionado e anotado com gráficos da FrameIDra. A NASA não endossa esta biblioteca.

</details>

## Acompanhe o desenvolvimento

Encontrou um caso em que o rastreador perdeu o alvo ou o leitor confundiu duas etiquetas? Abra uma [issue](https://github.com/juliosanzovodev/FrameIDra/issues) com a versão do Python, a resolução da imagem e um exemplo reproduzível sem dados pessoais.
