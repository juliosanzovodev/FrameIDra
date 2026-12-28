"""Build the README animations from the documented silent frame sequence."""
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from frameidra import Tracker, LineReader

OUT = Path('docs')
MINT = '#67ffe0'
WHITE = '#eff6ff'
FADE = '#9eafc2'
INK = '#09131f'


def text(draw, xy, value, size=14, color=WHITE, face='DejaVuSansMono'):
    draw.text(xy, value, fill=color, font=ImageFont.truetype(face+'.ttf', size), anchor='lt')


def corners(draw, box, length=12):
    x, y, r, b = box
    for u, dx in [(x, 1), (r, -1)]:
        for v, dy in [(y, 1), (b, -1)]:
            draw.line([(u+dx*length, v), (u, v), (u, v+dy*length)], MINT, 3)


def save(frames, name, duration):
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
        frame = Image.new('RGB', (960, 464), INK)
        scene = raw.crop((0, 65, 960, 529))
        opacity = np.tile(np.interp(np.arange(960), [0, 200, 470, 900], [251, 237, 22, 32]),
                          (464, 1)).astype('uint8')
        frame.paste(scene, mask=Image.fromarray(255-opacity))
        d = ImageDraw.Draw(frame)
        corners(d, (32, 33, 60, 61), 8)
        d.ellipse((43, 44, 49, 50), fill=MINT)
        text(d, (74, 34), 'FrameIDra', 28, WHITE, 'DejaVuSans-Bold')
        text(d, (32, 118), '01   /   OBJECT TRACKING', 13, MINT)
        text(d, (31, 153), 'Ascent', 46, WHITE, 'DejaVuSans-Bold')
        text(d, (33, 222), 'CRS-22   ·   FLIGHT VIEW', 13, FADE)
        d.line((33, 267, 242, 267), '#425464')
        text(d, (33, 291), 'CORRELATION', 13, FADE)
        text(d, (32, 318), f'{result.score:.3f}', 31)
        d.rectangle((33, 367, 237, 370), '#314154')
        d.rectangle((33, 367, 33+round(204*result.score), 370), MINT)
        text(d, (33, 417), f'FRAME   {i+1:03d}  /  060', 13)
        cy -= 65
        corners(d, (cx-23, cy-23, cx+23, cy+23))
        d.line([(cx+24, cy), (cx+67, cy), (720, 119), (746, 119)], MINT, 2)
        detail = Image.open(folder.parent/'detail'/path.name).convert('RGB')
        u, v = 4*cx-1600, 4*(cy+65)-480
        inset = detail.crop((u-84, v-84, u+84, v+84))
        frame.paste(inset, (746, 48))
        corners(d, (745, 47, 914, 216), 18)
        d.rectangle((745, 217, 914, 248), INK)
        text(d, (757, 226), 'ROI   /   4×', 13, MINT)
        images.append(frame.quantize(240, dither=Image.Dither.NONE))
    if len(images) != 60:
        raise ValueError('Expected 60 frames')
    save(images, 'tracking.gif', [80, 80, 90]*20)


def labels():
    vocabulary = ['ORBIT 07', 'VECTOR 24', 'NOVA 18']
    reader = LineReader(vocabulary)
    frames = []
    for label in vocabulary:
        crop = Image.new('L', (330, 82), 245)
        font = ImageFont.truetype('LiberationSans-Regular.ttf', 48)
        ImageDraw.Draw(crop).text((165, 41), label, anchor='mm', fill=15, font=font)
        result = reader.read(np.asarray(crop))
        if result != label:
            raise RuntimeError('Unexpected OCR result')
        for i in range(18):
            frame = Image.new('RGB', (960, 232), INK)
            d = ImageDraw.Draw(frame)
            text(d, (32, 28), '02   /   LINE OCR', 14, MINT)
            text(d, (32, 74), 'INPUT   ·   SYNTHETIC', 13, FADE)
            frame.paste(crop.convert('RGB'), (34, 108))
            corners(d, (28, 102, 369, 195))
            d.line((407, 149, 478, 149), MINT, 2)
            d.line([(470, 141), (478, 149), (470, 157)], MINT, 2)
            text(d, (522, 74), 'READER OUTPUT', 13, FADE)
            if i < 6:
                x = 36+int(i*65)
                d.line((x, 105, x, 193), '#00a786', 4)
                text(d, (522, 134), 'Reading…', 25, FADE)
            else:
                text(d, (522, 127), result, 40, MINT)
            frames.append(frame)
    save(frames, 'ocr.gif', 100)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    labels()
    flight(Path(sys.argv[1]))
