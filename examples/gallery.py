"""Build the README animations from the documented silent frame sequence."""
from functools import lru_cache
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from frameidra import Tracker, LineReader

OUT = Path('docs')
INK, CARD, RULE = '#0e1019', '#191c2b', '#34384b'
WHITE, SUB, VIOLET, MINT = '#fafaff', '#bbc0d9', '#b69aff', '#65efca'
MONO, BOLD = 'DejaVuSansMono', 'LiberationSans-Bold'


@lru_cache(None)
def font(face, size):
    return ImageFont.truetype(face + '.ttf', size)


def text(d, x, y, value, size=16, color=WHITE, face=MONO, anchor='lm'):
    d.text((x, y), value, font=font(face, size), fill=color, anchor=anchor)


def corners(d, box, length=13, color=MINT):
    x, y, r, b = box
    for u, dx in [(x, 1), (r, -1)]:
        for v, dy in [(y, 1), (b, -1)]:
            d.line([(u+dx*length, v), (u, v), (u, v+dy*length)], color, 3)


def canvas(title, index, count, height=436):
    frame = Image.new('RGB', (960, height), INK)
    d = ImageDraw.Draw(frame)
    corners(d, (28, 21, 51, 44), 7, VIOLET)
    d.ellipse((36, 29, 43, 36), fill=VIOLET)
    text(d, 64, 33, 'FrameIDra', 25, face=BOLD)
    d.line((207, 21, 207, 44), RULE, 2)
    text(d, 229, 33, title, 19, SUB, BOLD)
    text(d, 932, 33, f'{index+1:02d}  /  {count}', 16, SUB, anchor='rm')
    d.line((24, height-13, 935, height-13), RULE, 2)
    d.line((24, height-13, 24+int(911*(index+1)/count), height-13), VIOLET, 2)
    return frame, d


def paste(frame, source, xy, radius=14):
    mask = Image.new('L', source.size)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, source.width-1, source.height-1), radius, 255)
    frame.paste(source, xy, mask)


def save(frames, name, duration):
    OUT.mkdir(exist_ok=True)
    frames[0].save(OUT/name, save_all=True, append_images=frames[1:],
                   loop=0, duration=duration, optimize=True)


def flight(folder):
    images = []
    for i, path in enumerate(sorted(folder.glob('*.jpg'))):
        bgr = cv.imread(str(path))
        if i == 0:
            tracker = Tracker(bgr, (482, 222, 497, 245), radius=20)
        result = tracker.update(bgr)
        if result is None:
            raise RuntimeError(f'Target lost on frame {i}')
        x, y, r, b = result.box
        cx, cy = (x+r)//2, (y+b)//2
        raw = Image.fromarray(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
        frame, d = canvas('Rastreamento de objeto', i, 60, 484)
        scene = raw.crop((24, 28, 936, 420))
        # Preserve the launch footage beneath a quiet margin for the readout.
        opacity = np.interp(np.arange(912), [0, 140, 420, 700, 911],
                            [240, 211, 18, 16, 68]).astype('uint8')
        scene.paste(INK, (0, 0, 912, 392), Image.fromarray(np.tile(opacity, (392, 1))))
        paste(frame, scene, (24, 65))
        text(d, 56, 122, 'NASA   /   CRS-22', 17, WHITE)
        text(d, 54, 179, 'Ascensão', 46, WHITE, BOLD)
        text(d, 56, 338, 'CORRELAÇÃO', 16, SUB)
        text(d, 54, 380, f'{result.score:.3f}', 40, WHITE, BOLD)
        d.rounded_rectangle((56, 416, 236, 420), 2, RULE)
        d.rounded_rectangle((56, 416, 56+round(180*result.score), 420), 2, MINT)
        cy += 37
        corners(d, (cx-22, cy-22, cx+22, cy+22))
        d.line([(cx+24, cy), (cx+62, cy), (670, 198), (706, 198)], WHITE, 2)
        d.ellipse((cx+21, cy-3, cx+27, cy+3), fill=MINT)
        detail = Image.open(folder.parent/'detail'/path.name).convert('RGB')
        u, v = 4*cx-1600, 4*(cy-37)-480
        inset = detail.crop((u-84, v-84, u+84, v+84))
        d.rounded_rectangle((705, 104, 894, 329), 16, INK)
        paste(frame, inset, (716, 115), 8)
        corners(d, (775, 161, 825, 237), 11)
        text(d, 800, 305, 'DETALHE   4×', 16, MINT, anchor='mm')
        images.append(frame.quantize(240, dither=Image.Dither.NONE))
    if len(images) != 60:
        raise ValueError('Expected 60 frames')
    save(images, 'tracking.gif', [80, 80, 90]*20)


def labels():
    vocabulary = ['ORBIT 07', 'VECTOR 24', 'NOVA 18']
    reader = LineReader(vocabulary)
    frames = []
    for n, label in enumerate(vocabulary):
        crop = Image.new('L', (330, 82), 245)
        ImageDraw.Draw(crop).text((165, 41), label, anchor='mm', fill=15,
                                 font=font('LiberationSans-Regular', 48))
        result = reader.read(np.asarray(crop))
        if result != label:
            raise RuntimeError('Unexpected OCR result')
        for i in range(24):
            frame, d = canvas('Leitura de texto', n*24+i, 72, 324)
            d.rounded_rectangle((24, 65, 935, 297), 14, CARD)
            text(d, 64, 111, 'ETIQUETA', 17, SUB)
            paste(frame, crop.convert('RGB'), (64, 157), 7)
            corners(d, (55, 148, 402, 247), 16, VIOLET)
            d.line((449, 198, 498, 198), SUB, 2)
            d.line([(488, 189), (498, 198), (488, 207)], SUB, 2)
            text(d, 552, 111, 'RESULTADO DO OCR', 17, SUB)
            if i < 10:
                x = 64+round(i*330/9)
                d.line((x, 153, x, 243), '#8052ee', 4)
                text(d, 552, 198, 'Lendo…', 32, VIOLET, BOLD)
            else:
                text(d, 550, 198, result, 47, MINT, BOLD)
            frames.append(frame)
    save(frames, 'labels.gif', [80, 80, 90]*24)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        flight(Path(sys.argv[1]))
    else:
        OUT = Path('build/synthetic')
        OUT.mkdir(parents=True, exist_ok=True)
        labels()
