"""Generate before/after comparison sheet and 15-angle full-res contact sheet for Lin (01 · 林同学)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'deliverables' / '林同学精修'
OLD = ROOT / 'deliverables' / 'aty-real' / 'renders'


def load_font(size):
    for cand in [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\msyhbd.ttc', r'C:\Windows\Fonts\simhei.ttf']:
        if Path(cand).exists():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def fit_box(im, w, h, bg=(96, 102, 114)):
    im = im.convert('RGBA')
    canvas = Image.new('RGB', (w, h), bg)
    scale = min(w / im.width, h / im.height)
    nw, nh = max(1, int(im.width * scale)), max(1, int(im.height * scale))
    rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas.paste(rs, (ox, oy), rs if rs.mode == 'RGBA' else None)
    return canvas


def crop_upper(im, top_frac=0.0, bot_frac=0.38):
    w, h = im.size
    return im.crop((int(w * 0.16), int(h * top_frac), int(w * 0.84), int(h * bot_frac)))


def make_comparison():
    old_front = Image.open(OLD / 'stu-research-eng.png')
    old_rear = Image.open(OLD / 'stu-research-eng-rear.png')
    pairs = [
        ('正面五官、钛框与零穿模短发', crop_upper(old_front, 0.01, 0.34), Image.open(OUT / '07 · 正面检视.png')),
        ('后脑与渐变层次男士短发', crop_upper(old_rear, 0.01, 0.34), Image.open(OUT / '09 · 后脑短发.png')),
        ('11oz深灰工装斜纹与风琴侧袋', crop_upper(old_front, 0.48, 0.88), Image.open(OUT / '20 · 工装裤与侧袋.png')),
        ('白灰低帮校园运动鞋与鞋带', crop_upper(old_front, 0.80, 1.00), Image.open(OUT / '18 · 运动鞋.png')),
    ]
    cw, ch, pad, header = 640, 740, 28, 88
    sheet = Image.new('RGB', (pad + 4 * (cw + pad), header + pad + 2 * (ch + 44 + pad)), (28, 31, 37))
    draw = ImageDraw.Draw(sheet)
    f_title, f_sub, f_cap = load_font(34), load_font(20), load_font(20)
    draw.text((pad, 20), '林同学（01 · stu-research-eng）精修前后同角度近景对照', fill=(238, 241, 246), font=f_title)
    draw.text((pad, 62), '上排：旧版基础写实　|　下排：GNM v4 + 物理碰撞体零穿模10万短发 + 11oz深灰工装斜纹 + 暗调立体光影', fill=(168, 176, 190), font=f_sub)
    for i, (label, im_old, im_new) in enumerate(pairs):
        x = pad + i * (cw + pad)
        y0, y1 = header + pad, header + pad + ch + 44 + pad
        sheet.paste(fit_box(im_old, cw, ch, (232, 235, 239)), (x, y0))
        sheet.paste(fit_box(im_new, cw, ch, (96, 102, 114)), (x, y1))
        draw.rectangle([x, y0, x + cw - 1, y0 + ch - 1], outline=(82, 88, 98), width=2)
        draw.rectangle([x, y1, x + cw - 1, y1 + ch - 1], outline=(142, 152, 170), width=2)
        draw.text((x + 6, y0 + ch + 8), f'旧版 · {label}', fill=(160, 168, 180), font=f_cap)
        draw.text((x + 6, y1 + ch + 8), f'精修 · {label}', fill=(236, 240, 248), font=f_cap)
    out_path = OUT / '00 · 精修前后同角度近景对照.jpg'
    sheet.save(out_path, quality=93, subsampling=0)
    print(f'[Lin Sheets] Saved {out_path}', flush=True)


def make_overview():
    files = sorted([p for p in OUT.glob('[0-2][0-9] · *.png')])
    assert len(files) == 15, f'Expected 15 renders, found {len(files)}'
    cols, rows, cw, ch, pad, header = 5, 3, 560, 660, 24, 86
    sheet = Image.new('RGB', (pad + cols * (cw + pad), header + pad + rows * (ch + 38 + pad)), (28, 31, 37))
    draw = ImageDraw.Draw(sheet)
    f_title, f_sub, f_cap = load_font(34), load_font(20), load_font(20)
    draw.text((pad, 18), '林同学 · 15角度原分辨率终版检视总览（薄肌素体穿衣 · 零穿模暗调终版）', fill=(238, 241, 246), font=f_title)
    draw.text((pad, 58), 'Google GNM v4（17,662面）· 9套薄肌素体与人体/眼镜碰撞体 · 50,000根聚束零穿模短发 · 深炭灰蓝卫衣与11oz工装裤 · 严格对照设计图', fill=(168, 176, 190), font=f_sub)
    for idx, fp in enumerate(files):
        r, c = idx // cols, idx % cols
        x, y = pad + c * (cw + pad), header + pad + r * (ch + 38 + pad)
        sheet.paste(fit_box(Image.open(fp), cw, ch, (96, 102, 114)), (x, y))
        draw.rectangle([x, y, x + cw - 1, y + ch - 1], outline=(82, 88, 98), width=2)
        draw.text((x + 6, y + ch + 6), fp.stem, fill=(228, 232, 240), font=f_cap)
    out_path = OUT / '00 · 15角度终版检视总览.jpg'
    sheet.save(out_path, quality=93, subsampling=0)
    print(f'[Lin Sheets] Saved {out_path}', flush=True)


if __name__ == '__main__':
    make_comparison()
    make_overview()
