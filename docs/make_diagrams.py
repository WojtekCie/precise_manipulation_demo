#!/usr/bin/env python3
"""The README's method diagram and key numbers: docs/media/{pipeline,numbers}_{light,dark}.svg. Standard library only."""
from pathlib import Path

OUT = Path(__file__).resolve().parent / "media"
THEMES = {
    "light": dict(card="#f6f8fa", line="#d0d7de", ink="#1f2328", mute="#59636e", blue="#257de0", orange="#f47230",
                  metal="#aeb6c0", black="#2d333b", hole="#ffffff"),
    "dark": dict(card="#151b23", line="#3d444d", ink="#f0f6fc", mute="#9198a1", blue="#338ced", orange="#e76624",
                 metal="#656c76", black="#05070a", hole="#151b23"),
}
W, H, GAP, N = 228, 310, 20, 5
STEPS = [("Look", "One photo finds", "the switch"), ("Fit", "Up to 8 more views", "refine its pose"),
         ("Touch", "Four touches give", "height and tilt"), ("Slide", "The plug slides until", "it drops 0.2 mm"),
         ("Press", "18 N straight down,", "soft to the sides")]
NUMBERS = [("20/20", "base system on the", "ManipulationNet benchmark"), ("6 of 7", "switch placements where", "touch found the hole"),
           ("2.6 mm", "average camera error", "that the search absorbs"), ("5 of 6", "presses that seated the", "plug, in one placement")]
FONT = "-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif"


def jack(c, y=150):
    """The panel in section: metal, the black housing, the bore."""
    return (f'<path d="M14 {y}h74v34h-74zM140 {y}h74v34h-74z" fill="{c["metal"]}"/>'
            f'<path d="M88 {y - 5}h12v44h28v-44h12v54h-52z" fill="{c["black"]}"/>'
            f'<rect x="112" y="{y - 3}" width="4" height="42" rx="2" fill="{c["orange"]}"/>')


def plug(c, x, y):
    """Held plug, its face centre at x, y."""
    return (f'<g transform="translate({x} {y})"><rect x="-17" y="-88" width="34" height="52" rx="6" fill="{c["black"]}" '
            f'stroke="{c["line"]}"/><rect x="-11" y="-37" width="22" height="37" rx="2" fill="{c["blue"]}"/></g>')


def arrow(c, d):
    return f'<path d="{d}" fill="none" stroke="{c["orange"]}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'


def panel(c, x, y, s=1.0, edge=None, rot=0):
    e = edge or c["line"]
    return (f'<g transform="translate({x} {y}) rotate({rot}) scale({s})"><rect x="-60" y="-16" width="120" height="32" rx="2" '
            f'fill="{c["metal"]}" stroke="{e}" stroke-width="3"/><rect x="22" y="-8" width="14" height="15" fill="{c["black"]}" '
            f'stroke="{e}" stroke-width="2"/><rect x="45" y="-5" width="5" height="10" fill="{c["black"]}" stroke="{e}" stroke-width="2"/>'
            f'<rect x="-52" y="-5" width="8" height="5" fill="{c["black"]}" stroke="{e}" stroke-width="2"/>'
            f'<rect x="-36" y="-5" width="8" height="5" fill="{c["black"]}" stroke="{e}" stroke-width="2"/></g>')


def camera(c, x, y, rot=0):
    return (f'<g transform="translate({x} {y}) rotate({rot})"><path d="M0 8L-26 62H26z" fill="{c["blue"]}" opacity=".16"/>'
            f'<rect x="-18" y="-12" width="36" height="20" rx="5" fill="{c["blue"]}"/><circle cy="6" r="6" fill="{c["card"]}" '
            f'stroke="{c["blue"]}" stroke-width="3"/></g>')


def drawing(i, c):
    if i == 0:
        return camera(c, 114, 62) + panel(c, 114, 152, 0.9, rot=-12)
    if i == 1:
        return (camera(c, 44, 70, -38) + camera(c, 114, 46) + camera(c, 184, 70, 38) + panel(c, 114, 152, 1.15, "#2ea043"))
    if i == 2:
        dots = "".join(f'<circle cx="{x}" cy="{y}" r="5" fill="{c["orange"]}"/>' for x, y in ((82, 92), (146, 92), (82, 156), (146, 156)))
        return (f'<rect x="28" y="56" width="172" height="136" rx="3" fill="{c["metal"]}"/><rect x="66" y="76" width="96" height="96" '
                f'fill="{c["black"]}"/><circle cx="114" cy="128" r="30" fill="{c["metal"]}" opacity=".35"/>'
                f'<circle cx="114" cy="128" r="9" fill="{c["orange"]}" opacity=".55"/>{dots}')
    if i == 3:
        return jack(c) + plug(c, 72, 146) + arrow(c, "M98 112h28m-8 -8l8 8l-8 8")
    return plug(c, 114, 180).replace("<g ", '<g opacity="1" ') + jack(c).replace(f'fill="{c["orange"]}"', 'fill="none"') \
        + arrow(c, "M172 92v34m-8 -8l8 8l8 -8")


def svg(c):
    total = N * W + (N - 1) * GAP
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {H}" width="{total}" height="{H}" role="img" '
           'aria-label="Look, fit, touch, slide, press" font-family="' + FONT + '">']
    for i, (name, a, b) in enumerate(STEPS):
        x = i * (W + GAP)
        out.append(f'<g transform="translate({x} 0)"><rect x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="12" fill="{c["card"]}" '
                   f'stroke="{c["line"]}" stroke-width="1.5"/>{drawing(i, c)}'
                   f'<text x="20" y="{H - 68}" font-size="25" font-weight="600" fill="{c["ink"]}">{i + 1}. {name}</text>'
                   f'<text x="20" y="{H - 41}" font-size="18" fill="{c["mute"]}">{a}</text><text x="20" y="{H - 18}" font-size="18" fill="{c["mute"]}">{b}</text></g>')
        if i:
            out.append(f'<path d="M{x - 14} 110l8 8l-8 8" fill="none" stroke="{c["mute"]}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>')
    return "\n".join([*out, "</svg>\n"])


def numbers(c):
    w, h, n = 290, 150, len(NUMBERS)
    total = n * w + (n - 1) * GAP
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {h}" width="{total}" height="{h}" role="img" '
           f'aria-label="Key numbers" font-family="{FONT}">']
    for i, (big, a, b) in enumerate(NUMBERS):
        out.append(f'<g transform="translate({i * (w + GAP)} 0)"><rect x=".75" y=".75" width="{w - 1.5}" height="{h - 1.5}" rx="12" '
                   f'fill="{c["card"]}" stroke="{c["line"]}" stroke-width="1.5"/>'
                   f'<text x="22" y="62" font-size="44" font-weight="700" fill="{c["ink"]}">{big}</text>'
                   f'<text x="22" y="98" font-size="18" fill="{c["mute"]}">{a}</text>'
                   f'<text x="22" y="122" font-size="18" fill="{c["mute"]}">{b}</text></g>')
    return "\n".join([*out, "</svg>\n"])


for mode, colours in THEMES.items():
    (OUT / f"pipeline_{mode}.svg").write_text(svg(colours))
    (OUT / f"numbers_{mode}.svg").write_text(numbers(colours))
