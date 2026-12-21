"""Pack Cycles outputs for the stage with the same Pillow install as pack_surfaces."""
from pathlib import Path
import struct, json
from PIL import Image

base = Path(__file__).resolve().parents[1]
out = base / 'public/office'
work = base / 'artifacts/office'


def webp(src, dest, width, quality):
    with Image.open(src) as image:
        height = round(image.height * width / image.width)
        resized = image.convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
        resized.save(out / dest, quality=quality, method=6)


def pack_views(key):
    # Match the row-major indexing and inverted UV origin used by ringSample.
    atlas = Image.new('RGB', (1024, 512))
    for i in range(16):
        path = work / f'{key}-view-{i:02d}.png'
        with Image.open(path) as tile:
            if tile.size != (256, 128):
                raise ValueError(f'Expected a 256x128 panorama in {path}, got {tile.size}')
            atlas.paste(tile, (256 * (i % 4), 128 * (i // 4)))
    atlas.save(out / f'{key}-views.webp', quality=88, method=6)


out.mkdir(parents=True, exist_ok=True)
for key in ('day', 'night'):
    webp(work / (key+'.png'), key+'.webp', 3072, 93)
    webp(work / (key+'.png'), key+'-small.webp', 1536, 90)
    webp(work / (key+'-probe.png'), key+'-probe.webp', 768, 88)
    pack_views(key)
webp(base / 'src/assets/seminar/hunnan.png', 'campus.webp', 1240, 86)

# Preserve the original compressed Bentwood mesh, excluding the four
# discontinued exhibits. They are not part of the consultation room.
raw=(base/'public/models/rodin-studio.glb').read_bytes()
n=struct.unpack_from('<I',raw,12)[0]
j=json.loads(raw[20:20+n])
assert j['nodes'][0]['name']=='Bentwood' and j['images'][0]['bufferView']==1
for k in ['meshes','nodes','materials','images','textures','samplers']:
    j[k]=j[k][:1]
j['scenes'][0]['nodes']=[0]
j['accessors']=j['accessors'][:4]
j['bufferViews']=j['bufferViews'][:2]
size=j['bufferViews'][1]['byteOffset']+j['bufferViews'][1]['byteLength']
j['buffers'][0]['byteLength']=size
binary=raw[n+28:n+28+size]+bytes(-size%4)
js=json.dumps(j,separators=(',',':')).encode()
js+=b' '*(-len(js)%4)
(out/'chair.glb').write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(js)+len(binary),len(js),b'JSON')+js+
    struct.pack('<I4s',len(binary),b'BIN\0')+binary)
