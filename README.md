# FrameIDra

> Acompanhe um objeto em vídeo, encontre painéis inclinados e leia etiquetas em Python.

![Versão 0.2.0](https://img.shields.io/badge/vers%C3%A3o-0.2.0-8A63D2?style=for-the-badge)
![Python 3.10 ou superior](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV 4.6 ou superior](https://img.shields.io/badge/OpenCV-4.6%2B-4169E1?style=for-the-badge&logo=opencv&logoColor=white)

**FrameIDra** é uma biblioteca de visão computacional que processa imagens e vídeos localmente em CPU. Você pode acompanhar uma região escolhida no primeiro quadro, detectar painéis pelo padrão visual ou reconhecer uma linha de texto entre opções conhecidas.

> **Estado atual** · O rastreador usa uma caixa inicial de tamanho fixo. O detector procura painéis com faixa ciano. O OCR trabalha com vocabulário fechado.

## Prévia do fluxo

Os quatro GIFs usam filmagens reais em **4K UHD (3840 × 2160)**. Para exibição no GitHub, cada animação tem 960 pixels de largura, 12 quadros por segundo e nenhuma faixa de áudio. [Fontes e licenças](#fontes-e-licenças)

![Rastreamento da ponta do foguete CRS-22 durante a subida, com correlação e detalhe ampliado](docs/tracking.gif)

Na decolagem da missão CRS-22, a caixa inicial marca a ponta do foguete. Nos 60 quadros da demonstração, o `Tracker` compara a região com a referência inicial. O detalhe à direita usa a gravação em 4K. A correlação mede semelhança visual.

## O que a biblioteca resolve

| Quando você tem… | Use | O que recebe |
| --- | --- | --- |
| Uma região escolhida no primeiro quadro | [`Tracker`](#acompanhe-um-objeto) | Posição e correlação ao longo do vídeo |
| Um painel que muda de orientação | [`Precisao`](#localize-um-painel-inclinado) | Contorno e recorte orientado quando disponível |
| Uma etiqueta com valores conhecidos | [`LineReader`](#leia-texto-em-vídeo) | A opção mais próxima ou `None` |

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

### Três alvos em uma cena

![Três bases de turbinas eólicas acompanhadas em Maasvlakte, com a correlação individual de cada região](docs/wind.gif)

Na costa de Maasvlakte, nos Países Baixos, a câmera se move enquanto as pás giram. Cada número indica uma região escolhida manualmente na base de uma torre. Três instâncias independentes de `Tracker` atualizam as posições e as correlações.

### Quando o trem encobre o sinal

![O trem ICE entra na estação de Nuremberg e encobre o sinal que a FrameIDra acompanhava](docs/rail.gif)

A caixa acompanha o sinal ferroviário do outro lado da via. Quando o trem bloqueia a visão e a correlação cai abaixo de 0,80, `update` retorna `None`. A demonstração remove a marcação e o detalhe ampliado.

## Localize um painel inclinado

O detector procura um topo claro, uma faixa ciano central e uma base azul escura. Ele testa as posições vertical e lateral, estima a inclinação pelo contorno da faixa e gira somente a região candidata. Cada quadro precisa trazer evidência visual nova.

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

| Estado | Saída de `observar` | Geometria |
| --- | --- | --- |
| Localizado | Recorte orientado e caixa | Quatro vértices |
| Parcial | `(None, None)` | Caixa visível em `parcial`. Os vértices estimados podem sair da imagem |
| Em busca | `(None, None)` | Sem alvo único validado |

Uma oclusão interna pode ainda deixar um recorte disponível se o padrão permanecer visível. O detector não reconstrói texto escondido. Desfoque, reflexos e desenhos com as mesmas cores podem provocar perdas ou confusões.

## Leia texto em vídeo

![Contagem regressiva da NASA com os segundos destacados e lidos pela FrameIDra](docs/ocr.gif)

O relógio da missão CRS-22 mostra a contagem de **09 a 04 segundos**. O exemplo recorta a área dos segundos, corrige a inclinação dos caracteres e separa os dois dígitos. Cada um passa pelo `LineReader` com as opções de 0 a 9 e limiar de 0,50, ajustado para esse painel. Se a leitura for inconclusiva, o script tenta remover a diagonal do zero riscado. O resultado exibido vem da imagem de cada quadro.

### Teste com uma etiqueta

O exemplo abaixo cria uma linha em memória para você testar o leitor sem baixar o vídeo.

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

## Fontes e licenças

| GIF | Filmagem original no Wikimedia Commons | Crédito e licença |
| --- | --- | --- |
| [Lançamento](docs/tracking.gif) e [OCR](docs/ocr.gif) | [SpaceX CRS-22 Isolated Launch Views – 4K](https://commons.wikimedia.org/wiki/File:SpaceX_CRS-22_Isolated_Launch_Views_-_4K.webm) | NASA / Amber Jean Watson, 2021 · domínio público nos EUA |
| [Turbinas](docs/wind.gif) | [Windturbines Maasvlakte 2 - 4](https://commons.wikimedia.org/wiki/File:Windturbines_Maasvlakte_2_-_4.webm) | Sten van Houwelingen · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Estação](docs/rail.gif) | [ICE arrival at Nürnberg Hauptbahnhof 105125](https://commons.wikimedia.org/wiki/File:ICE_arrival_at_N%C3%BCrnberg_Hauptbahnhof_105125.webm) | Quahadi · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

Os trechos foram recortados, redimensionados e anotados pela FrameIDra. O vídeo da estação também foi girado. A adaptação `docs/wind.gif` é distribuída sob [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). A NASA não endossa esta biblioteca.

## Reproduza as demonstrações

<details>
<summary>Gerar os quatro GIFs com Python e FFmpeg</summary>

Com a biblioteca instalada, use as fontes Liberation Sans Regular e Bold e DejaVu Sans Mono. Salve os originais 4K da tabela como `launch.webm`, `wind.webm` e `rail.webm` na raiz do repositório. Use pastas de saída vazias.

```bash
mkdir -p build/{frames,detail,clock,wind,rail}
ffmpeg -ss 148 -i launch.webm -t 5 -an -vf 'fps=12,scale=960:540' -q:v 2 build/frames/%03d.jpg
ffmpeg -ss 148 -i launch.webm -t 5 -an -vf 'fps=12,crop=640:720:1600:480' -q:v 2 build/detail/%03d.jpg
ffmpeg -ss 12 -i launch.webm -t 5 -an -vf 'fps=12,crop=1320:600:2360:1360' -q:v 2 build/clock/%03d.jpg
ffmpeg -i wind.webm -t 3 -an -vf 'fps=12,scale=960:540' -q:v 2 build/wind/%03d.jpg
ffmpeg -ss 5 -i rail.webm -t 5 -an -vf 'fps=12,transpose=clock,scale=720:1280,crop=720:620:0:250' -q:v 2 build/rail/%03d.jpg
python examples/gallery.py build/frames
python examples/footage.py build
```

O [exemplo do lançamento](examples/gallery.py) gera o GIF do foguete. As [outras três cenas](examples/footage.py) incluem as caixas iniciais, os parâmetros do OCR e os critérios usados para ocultar um alvo perdido.

</details>

## Acompanhe o desenvolvimento

Encontrou um caso em que o rastreador perdeu o alvo ou o leitor confundiu duas etiquetas? Abra uma [issue](https://github.com/juliosanzovodev/FrameIDra/issues) com a versão do Python, a resolução da imagem e um exemplo reproduzível sem dados pessoais.
