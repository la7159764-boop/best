"""Download only the CC0 maps used in the consulting office."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
import json
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

folder = Path(__file__).resolve().parents[1] / 'artifacts/materials'
assets={'oak_veneer_02':['Diffuse','arm','Displacement'],'wool_boucle':['Diffuse','arm','Displacement'],
        'walnut_veneer_02':['Diffuse'],'rough_linen':['Diffuse'],'poly_wool_herringbone':['Diffuse','nor_gl'],
        'plastered_wall':['Diffuse'],'floor_tiles_02':['Diffuse'],'cotton_jersey':['Diffuse']}


def download(url):
    request = Request(url, headers={'User-Agent': 'ZhiwuOffice/1.0'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                return response.read()
        except (URLError, TimeoutError, ConnectionError) as error:
            if isinstance(error, HTTPError) and error.code < 500 and error.code != 429:
                raise
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def get(key):
    meta = json.loads(download('https://api.polyhaven.com/files/' + key))
    for name in assets[key]:
        extension = 'png' if (key, name) == ('oak_veneer_02', 'Displacement') else 'jpg'
        info = meta[name]['1k'][extension]
        dst = folder / f'{key}_{name}.{extension}'
        if not dst.is_file() or md5(dst.read_bytes()).hexdigest() != info['md5']:
            data = download(info['url'])
            if md5(data).hexdigest() != info['md5']:
                raise ValueError(f'Poly Haven MD5 mismatch for {dst.name}')
            temporary = dst.with_suffix(dst.suffix + '.part')
            temporary.write_bytes(data)
            temporary.replace(dst)
        print(dst.name, dst.stat().st_size, flush=True)


if __name__ == '__main__':
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, assets))
