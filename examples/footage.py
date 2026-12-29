"""Render the real-footage examples. See README for source files and frame extraction."""
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageColor

from frameidra import LineReader, Tracker
from gallery import canvas, corners, paste, save, text, BOLD, CARD, INK, MINT, SUB, VIOLET, WHITE


def source(folder, name, count):
    files = sorted((folder / name).glob('*.jpg'))
    if len(files) != count:
        raise ValueError(f'{name}: expected {count} frames, found {len(files)}')
    for i, path in enumerate(files):
        yield i, cv.imread(str(path))


def render(frames, name):
    # Share a palette across the loop to limit flicker and transfer size.
    sample = Image.new('RGB', (320, 160*12))
    for i, im in enumerate(frames[::len(frames)//12]):
        sample.paste(im.resize((320, 160), Image.Resampling.NEAREST), (0, 160*i))
    palette = sample.quantize(128, dither=Image.Dither.NONE)
    accents = [INK, CARD, SUB, WHITE, MINT, VIOLET, '#ffce80']
    colors = [v for color in accents for v in ImageColor.getrgb(color)]
    palette.putpalette(palette.getpalette()[:128*3] + colors)
    save([im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames],
         name + '.gif', [80, 80, 90]*(len(frames)//3))


def digit(reader, mask, box):
    x, y, w, h = box
    patch = np.pad(mask[y:y+h, x:x+w], 20)

    def read():
        return reader.read(cv.erode(patch, np.ones((4, 4), np.uint8)))

    result = read()
    if result is not None:
        return result
    # The countdown display uses a slashed zero. Retry after joining
    # the two internal holes when the regular glyph was inconclusive.
    contours, tree = cv.findContours(patch, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    holes = [c for i, c in enumerate(contours)
             if tree[0, i, 3] >= 0 and 260 < cv.contourArea(c) < 1200]
    if len(holes) == 2:
        cv.fillConvexPoly(patch, cv.convexHull(np.vstack(holes)), 0)
        return read()
    return None


def countdown(folder):
    reader = LineReader('0123456789', threshold=.50)
    frames, results = [], []
    for i, bgr in source(folder, 'clock', 60):
        gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)[245:363, 940:1180]
        upright = cv.warpAffine(gray, np.float32([[1, .21, 0], [0, 1, 0]]), (260, 118))
        mask = cv.threshold(upright, 90, 255, cv.THRESH_BINARY)[1]
        boxes = sorted(cv.boundingRect(c) for c in cv.findContours(
            mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0] if cv.boundingRect(c)[3] > 55)
        value = ''.join(digit(reader, mask, box) or '?' for box in boxes) if len(boxes) == 2 else '—'
        results.append(value)
        frame, d = canvas('OCR da contagem regressiva', i, 60, 410)
        photo = Image.fromarray(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
        paste(frame, photo.resize((660, 300), Image.Resampling.LANCZOS), (24, 65))
        corners(d, (496, 186, 615, 248), 13)
        d.rounded_rectangle((700, 65, 935, 365), 14, CARD)
        text(d, 818, 111, 'SEGUNDOS', 17, SUB, anchor='mm')
        text(d, 818, 197, value, 85, MINT if value.isdigit() else SUB, BOLD, 'mm')
        paste(frame, photo.crop((940, 245, 1180, 363)).resize((180, 89)), (728, 253), 7)
        frames.append(frame)
    print('OCR', results, flush=True)
    render(frames, 'ocr')


def rail(folder):
    frames, hits = [], []
    for i, bgr in source(folder, 'rail', 60):
        if not i:
            tracker = Tracker(bgr, (191, 308, 208, 338), radius=10, threshold=.80)
        result = tracker.update(bgr)
        hits.append(result is not None)
        frame, d = canvas('Oclusão na plataforma', i, 60, 478)
        scene = Image.fromarray(cv.cvtColor(bgr, cv.COLOR_BGR2RGB)).crop((0, 129, 720, 565))
        scene = scene.resize((640, 388), Image.Resampling.LANCZOS)
        paste(frame, scene, (24, 65))
        d.rounded_rectangle((680, 65, 935, 453), 14, CARD)
        text(d, 808, 113, 'SINAL FERROVIÁRIO', 16, SUB, anchor='mm')
        if result:
            x, y, r, b = result.box
            u, v = round((x+r)*4/9), round(((y+b)/2-129)*8/9)
            zoom = scene.crop((u-40, v-40, u+40, v+40)).resize((160, 160))
            paste(frame, zoom, (728, 157), 9)
            corners(d, (u+6, v+42, u+42, v+88), 10)
            corners(d, (781, 196, 835, 278), 12)
            text(d, 808, 363, 'Localizado', 27, MINT, BOLD, 'mm')
            text(d, 808, 407, f'Correlação  {result.score:.2f}', 16, SUB, anchor='mm')
        else:
            d.rounded_rectangle((728, 157, 887, 316), 9, outline=SUB)
            text(d, 808, 237, '—', 34, SUB, anchor='mm')
            text(d, 808, 363, 'Sem alvo', 27, VIOLET, BOLD, 'mm')
            text(d, 808, 407, 'Sem recorte', 16, SUB, anchor='mm')
        frames.append(frame)
    print('Rail', sum(hits), len(hits), flush=True)
    assert hits[0] and not hits[-1]
    render(frames, 'rail')


def wind(folder):
    frames = []
    boxes = [(326, 309, 344, 330), (402, 305, 431, 353), (501, 297, 533, 356)]
    colors = (MINT, '#ffce80', VIOLET)
    for i, bgr in source(folder, 'wind', 36):
        if not i:
            trackers = [Tracker(bgr, box, radius=10, threshold=.72) for box in boxes]
        frame, d = canvas('Rastreamento simultâneo', i, 36, 484)
        scene = Image.fromarray(cv.cvtColor(bgr, cv.COLOR_BGR2RGB)).crop((24, 15, 936, 407))
        paste(frame, scene, (24, 65))
        d.rounded_rectangle((674, 99, 904, 303), 14, INK)
        text(d, 699, 134, 'CORRELAÇÃO', 17, SUB)
        for j, (tracker, color) in enumerate(zip(trackers, colors)):
            result = tracker.update(bgr)
            if result is None:
                raise ValueError(f'Turbine {j+1} lost at frame {i}')
            x, y, r, b = result.box
            label = f'0{j+1}'
            corners(d, (x-7, y+43, r+7, b+57), 10, INK)
            corners(d, (x-6, y+44, r+6, b+56), 9, color)
            cx = (x+r)//2
            d.rounded_rectangle((cx-19, y+8, cx+19, y+36), 6, INK)
            text(d, cx, y+22, label, 16, color, anchor='mm')
            text(d, 699, 182+j*43, label, 19, color)
            text(d, 880, 182+j*43, f'{result.score:.3f}', 22, WHITE, anchor='rm')
        frames.append(frame)
    render(frames, 'wind')


if __name__ == '__main__':
    root = Path(sys.argv[1])
    countdown(root)
    rail(root)
    wind(root)
