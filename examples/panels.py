"""Render synthetic panels with real per-frame detections."""
import math
from collections import Counter
from pathlib import Path

import gallery

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from frameidra import Precisao
from gallery import save, text, canvas, paste, BOLD, MINT, SUB, INK, VIOLET, RULE, CARD


def panel():
    image = Image.new('RGB', (264, 428), '#f3f4ff')
    d = ImageDraw.Draw(image)
    d.rectangle((0, 180, 263, 427), fill='#191956')
    d.rectangle((12, 178, 251, 249), fill='#09bbde')
    d.ellipse((27, 27, 83, 83), fill='#7151ce')
    d.arc((12, 45, 98, 65), 0, 180, fill=INK, width=5)
    text(d, 101, 57, 'ORBIT', 36, INK, BOLD)
    text(d, 28, 133, 'STUDIO  /  07', 22, '#343957')
    for k in range(9):
        d.arc((78+k*12, 166, 260+k*12, 301), 198, 250, fill='#50d5ea', width=3)
    text(d, 26, 308, 'NOVA 18', 41, face=BOLD)
    for i in range(45):
        d.line((30+i*4.5, 364, 30+i*4.5, 394), '#c3b6ff', 1+(i*i+3*i)%3)
    return cv.resize(cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR),
                     (132, 214), interpolation=cv.INTER_AREA)


def background():
    y, x = np.mgrid[:340, :560]
    glow = np.exp(-((x-280)**2+(y-145)**2)/41000)
    pixels = np.stack([38+39*glow, 29+12*glow, 26+16*glow], axis=-1).astype('uint8')
    pixels[10::20, 10::20] += 26
    return pixels


def render(partial):
    tracker = Precisao()
    source, base = panel(), background()
    center = (source.shape[1]//2, source.shape[0]//2)
    frames, states = [], Counter()
    for i in range(72):
        t = i*math.tau/72
        x = 280 + 124*math.sin(t)
        y = 170 + (86 if partial else 0)*math.sin(t)
        angle = 0 if partial else 56*math.sin(t)
        matrix = cv.getRotationMatrix2D(center, angle, 1.)
        matrix[:, 2] += (x-center[0], y-center[1])
        scene = cv.warpAffine(source, matrix, (560, 340), dst=base.copy(),
                              borderMode=cv.BORDER_TRANSPARENT)
        if partial:
            # A neutral foreground covers the band in the middle of the loop.
            size = int(100*max(0, -math.cos(t))**8)
            if size:
                cv.rectangle(scene, (0, 170-size), (559, 170+size), (65, 53, 48), -1)
                cv.line(scene, (0, 170-size), (559, 170-size), (108, 94, 90), 1)
        crop, box = tracker.observar(scene, i/12)
        state, accent = ('Localizado', MINT) if box else (
            ('Parcial', '#ffcd80') if tracker.parcial else ('Em busca', VIOLET))
        states[state] += 1
        image, d = canvas('Visibilidade parcial' if partial else 'Rotação do painel', i, 72)
        view = Image.fromarray(cv.cvtColor(scene, cv.COLOR_BGR2RGB))
        if tracker.vertices is not None:
            bounds = ImageDraw.Draw(view)
            pts = [tuple(map(round, pt)) for pt in tracker.vertices]
            bounds.line(pts+[pts[0]], accent, 2)
            for u, v in pts:
                bounds.ellipse((u-4, v-4, u+4, v+4), fill=accent, outline=INK)
        paste(image, view, (24, 65))
        d.rounded_rectangle((600, 65, 935, 404), 14, CARD)
        text(d, 768, 103, 'RECORTE ORIENTADO', 16, SUB, anchor='mm')
        if crop is not None:
            result = Image.fromarray(cv.cvtColor(crop, cv.COLOR_BGR2RGB))
            result.thumbnail((128, 189), Image.Resampling.LANCZOS)
            paste(image, result, (768-result.width//2, 229-result.height//2), 6)
        else:
            d.rounded_rectangle((710, 135, 826, 323), 7, outline=RULE, width=2)
            text(d, 768, 229, '—', 32, SUB, anchor='mm')
        text(d, 768, 362, state, 27, accent, BOLD, 'mm')
        frames.append(image)
    name = 'visibility.gif' if partial else 'rotation.gif'
    print(name, states)
    assert states['Localizado'] >= 20
    if partial:
        assert states['Parcial'] and states['Em busca']
    save(frames, name, [80, 80, 90]*24)


if __name__ == '__main__':
    gallery.OUT = Path('build/synthetic')
    gallery.OUT.mkdir(parents=True, exist_ok=True)
    render(False)
    render(True)
