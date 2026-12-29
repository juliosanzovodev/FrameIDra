"""Generate silent README examples with real per-frame results."""
import math
from collections import Counter

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from frameidra import Precisao
from gallery import save, text, MINT, FADE, INK


def panel():
    image = Image.new('RGB', (128, 208), '#e2effc')
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 88, 127, 207), fill='#171d4c')
    draw.rectangle((6, 86, 121, 121), fill='#08bddf')
    for i in range(3):
        draw.rounded_rectangle((18+i*11, 24-i*4, 24+i*11, 44), 3, fill='#244478')
    text(draw, (17, 55), 'Orbit', 20, INK, 'DejaVuSans-Bold')
    text(draw, (17, 139), 'LAB  07', 18)
    for i in range(29):
        draw.line((18+3*i, 176, 18+3*i, 189), '#abbedc', 1+i%2)
    return cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)


def render(partial):
    tracker = Precisao()
    source = panel()
    if not partial:
        source = cv.resize(source, (100, 162), interpolation=cv.INTER_AREA)
    center = (source.shape[1]//2, source.shape[0]//2)
    frames, states = [], Counter()
    for i in range(72):
        t = i*math.tau/72
        x = 250 + 126*math.sin(t)
        y = 160 + (72 if partial else 0)*math.sin(t)
        angle = 0 if partial else 56*math.sin(t)
        matrix = cv.getRotationMatrix2D(center, angle, 1.)
        matrix[:, 2] += (x-center[0], y-center[1])
        background = np.full((320, 500, 3), (30, 20, 12), np.uint8)
        background[::20, ::20] = (93, 76, 52)
        scene = cv.warpAffine(source, matrix, (500, 320), dst=background,
                              borderMode=cv.BORDER_TRANSPARENT)
        if partial:
            # A neutral foreground temporarily covers the central band.
            size = int(100*max(0, math.cos(t-math.pi))**8)
            if size:
                cv.rectangle(scene, (0, 160-size), (499, 160+size), (60, 47, 35), -1)
        crop, box = tracker.observar(scene, i/12)
        state, accent = ('LOCKED', MINT) if box else (
            ('PARTIAL', '#ffca72') if tracker.parcial else ('SEARCH', '#f390a5'))
        states[state] += 1
        image = Image.new('RGB', (840, 376), INK)
        image.paste(Image.fromarray(cv.cvtColor(scene, cv.COLOR_BGR2RGB)), (20, 36))
        d = ImageDraw.Draw(image)
        if tracker.vertices is not None:
            pts = [(round(u)+20, round(v)+36) for u, v in tracker.vertices]
            d.line(pts+[pts[0]], accent, 2)
            for u, v in pts:
                d.ellipse((u-4, v-4, u+4, v+4), fill=accent)
        d.rectangle((0, 0, 839, 35), fill=INK)
        d.rectangle((0, 356, 839, 375), fill=INK)
        text(d, (20, 11), 'FRAMEIDRA    /    0.2', 12, MINT)
        text(d, (400, 11), 'FRAME   %03d'%i, 12, FADE)
        text(d, (552, 45), 'VISIBILITY' if partial else 'ROTATION', 13, FADE)
        text(d, (551, 72), state, 33, accent, 'DejaVuSans-Bold')
        d.line((552, 126, 807, 126), '#304255')
        text(d, (552, 149), 'CROP', 13, FADE)
        text(d, (552, 174), 'READY' if crop is not None else 'NONE', 20)
        if crop is not None:
            image.paste(Image.fromarray(cv.cvtColor(cv.resize(crop, (88, 143)),
                                                   cv.COLOR_BGR2RGB)), (720, 149))
        text(d, (552, 245), 'BOX / PX', 13, FADE)
        bounds = box or tracker.parcial
        text(d, (552, 268), '%d x %d'%(bounds[2]-bounds[0], bounds[3]-bounds[1])
             if bounds else '--', 17)
        d.line((552, 332, 807, 332), '#304255', 3)
        d.line((552, 332, 552+255*i/71, 332), accent, 3)
        frames.append(image)
    name = 'visibility.gif' if partial else 'rotation.gif'
    print(name, states)
    assert states["LOCKED"] >= 20
    if partial:
        assert states["PARTIAL"] and states["SEARCH"]
    save(frames, name, 80)


if __name__ == '__main__':
    render(False)
    render(True)
