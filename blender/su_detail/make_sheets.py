"""Generate before/after comparison sheet and 15-angle full-res contact sheet for Su (04 · 苏同学)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'deliverables' / '苏同学精修'
OLD = ROOT / 'deliverables' / 'aty-real' / 'renders'
PHOTO = ROOT / 'deliverables' / 'aty-real' / 'photos' / 'stu-freshman-explore.png'


def load_font(size):
    for cand in [
        r'C:\Windows\Fonts\msyh.ttc',
        r'C:\Windows\Fonts\msyhbd.ttc',
        r'C:\Windows\Fonts\simhei.ttf',
    ]:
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
    y0, y1 = int(h * top_frac), int(h * bot_frac)
    x0, x1 = int(w * 0.16), int(w * 0.84)
    return im.crop((x0, y0, x1, y1))


def make_comparison():
    old_front = Image.open(OLD / 'stu-freshman-explore.png')
    old_rear = Image.open(OLD / 'stu-freshman-explore-rear.png')
    new_front = Image.open(OUT / '07 · 正面检视.png')
    new_rear = Image.open(OUT / '09 · 后脑马尾.png')
    new_cloth = Image.open(OUT / '15 · 卫衣与拉链.png')
    new_shoes = Image.open(OUT / '18 · 慢跑鞋.png')
    old_body_cloth = crop_upper(old_front, 0.22, 0.62)
    old_shoes = crop_upper(old_front, 0.80, 1.00)

    pairs = [
        ('正面五官与空气刘海（旧版 vs 精修）', crop_upper(old_front, 0.01, 0.34), new_front),
        ('后脑与高马尾发丝（旧版 vs 精修）', crop_upper(old_rear, 0.01, 0.34), new_rear),
        ('鼠尾草绿拉链卫衣与褶皱（旧版 vs 精修）', old_body_cloth, new_cloth),
        ('复古系带慢跑鞋与鞋带（旧版 vs 精修）', old_shoes, new_shoes),
    ]

    cw, ch = 640, 740
    pad = 28
    header = 88
    cols = 4
    W = pad + cols * (cw + pad)
    H = header + pad + 2 * (ch + 44 + pad)
    sheet = Image.new('RGB', (W, H), (28, 31, 37))
    draw = ImageDraw.Draw(sheet)
    f_title = load_font(34)
    f_sub = load_font(20)
    f_cap = load_font(20)

    draw.text((pad, 20), '苏同学（04 · stu-freshman-explore）精修前后同角度近景对照', fill=(238, 241, 246), font=f_title)
    draw.text((pad, 62), '上排：旧版基础写实　|　下排：GNM v4 + 物理碰撞体零穿模10万发丝 + 400gsm毛圈卫裤 + 暗调立体光影', fill=(168, 176, 190), font=f_sub)

    for i, (label, im_old, im_new) in enumerate(pairs):
        x = pad + i * (cw + pad)
        y0 = header + pad
        y1 = y0 + ch + 44 + pad
        tile_old = fit_box(im_old, cw, ch, (232, 235, 239))
        tile_new = fit_box(im_new, cw, ch, (96, 102, 114))
        sheet.paste(tile_old, (x, y0))
        sheet.paste(tile_new, (x, y1))
        draw.rectangle([x, y0, x + cw - 1, y0 + ch - 1], outline=(82, 88, 98), width=2)
        draw.rectangle([x, y1, x + cw - 1, y1 + ch - 1], outline=(142, 165, 152), width=2)
        draw.text((x + 6, y0 + ch + 8), f'旧版 · {label.split("（")[0]}', fill=(160, 168, 180), font=f_cap)
        draw.text((x + 6, y1 + ch + 8), f'精修 · {label.split("（")[0]}', fill=(236, 240, 248), font=f_cap)

    out_path = OUT / '00 · 精修前后同角度近景对照.jpg'
    sheet.save(out_path, quality=93, subsampling=0)
    print(f'[Sheets] Saved {out_path} ({sheet.size})', flush=True)


def make_overview():
    files = sorted([p for p in OUT.glob('[0-2][0-9] · *.png')])
    assert len(files) == 15, f'Expected 15 renders, found {len(files)}'
    cols, rows = 5, 3
    cw, ch = 560, 660
    pad = 24
    header = 86
    W = pad + cols * (cw + pad)
    H = header + pad + rows * (ch + 38 + pad)
    sheet = Image.new('RGB', (W, H), (28, 31, 37))
    draw = ImageDraw.Draw(sheet)
    f_title = load_font(34)
    f_sub = load_font(20)
    f_cap = load_font(20)

    draw.text((pad, 18), '苏同学 · 15角度原分辨率终版检视总览（薄肌素体穿衣 · 零穿模暗调终版）', fill=(238, 241, 246), font=f_title)
    draw.text((pad, 58), 'Google GNM v4（17,662面）· 7套薄肌素体与人体碰撞体 · 100,000根零穿模发丝 · 400gsm毛圈卫裤 · AgX暗调立体布光', fill=(168, 176, 190), font=f_sub)

    for idx, fp in enumerate(files):
        r = idx // cols
        c = idx % cols
        x = pad + c * (cw + pad)
        y = header + pad + r * (ch + 38 + pad)
        im = Image.open(fp)
        tile = fit_box(im, cw, ch, (96, 102, 114))
        sheet.paste(tile, (x, y))
        draw.rectangle([x, y, x + cw - 1, y + ch - 1], outline=(82, 88, 98), width=2)
        draw.text((x + 6, y + ch + 6), fp.stem, fill=(228, 232, 240), font=f_cap)

    out_path = OUT / '00 · 15角度终版检视总览.jpg'
    sheet.save(out_path, quality=93, subsampling=0)
    print(f'[Sheets] Saved {out_path} ({sheet.size})', flush=True)


if __name__ == '__main__':
    make_comparison()
    make_overview()
