"""Fetch only geometry, maps, rig weights and blendshape data. No add-on code."""
import concurrent.futures
from pathlib import Path
import zipfile
import requests

features = ["targets/"+t+".target.gz" for t in (
    "cheek/l-cheek-volume-incr","cheek/r-cheek-volume-incr","chin/chin-width-incr","head/head-round",
    "head/head-age-incr","head/head-scale-horiz-incr","chin/chin-prominent-incr",
    "head/head-square","eyes/l-eye-height2-incr","eyes/r-eye-height2-incr",
    "nose/nose-scale-vert-incr","mouth/mouth-cupidsbow-width-incr")]


root = Path("artifacts/human")
root.mkdir(parents=True, exist_ok=True)
commit = "232321450cb8f1090efb30dd70465c6749dc94d6"
targets = [f"{e}-{g}-young" for g in ("female","male") for e in ("asian","caucasian")]
targets += [f"asian-{g}-old" for g in ("female","male")]
targets += [f"universal-{g}-young-{m}muscle-averageweight" for g in ("female","male") for m in ("average","max")]
features += [f"targets/{folder}/{side}-{region}-muscle-incr.target.gz" for side in ("l","r")
             for folder,region in (("arms","upperarm"),("arms","lowerarm"),("arms","upperarm-shoulder"),
                                   ("legs","upperleg"),("legs","lowerleg"))]
files = features + ["3dobjs/base.obj","rigs/standard/rig.default.json","rigs/standard/weights.default.json",
         "asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip",
         "asset_packs/suits01/suits01_cc0.zip","functional/faceunits01.zip"]
files += ["targets/macrodetails/"+n+".target.gz" for n in targets]


def fetch(name):
    path = root/Path(name).name
    if not path.exists():
        base = "https://files.makehumancommunity.org/" if name.endswith(".zip") else (
            f"https://raw.githubusercontent.com/makehumancommunity/mpfb2/{commit}/src/mpfb/data/")
        response = requests.get(base+name, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    if name.endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            for item in archive.namelist():
                if item.endswith((".mhclo",".obj",".mhmat",".png",".target",".jpg",".json")):
                    archive.extract(item,root)


with concurrent.futures.ThreadPoolExecutor(6) as pool:
    list(pool.map(fetch,files))

from PIL import Image
for p in list(root.rglob("*.png")):
    if "maps" in p.parts:
        continue
    for size in (512,1024,2048):
        if size==2048 and "skins" not in p.parts:
            continue
        dest = root/"maps"/str(size)/p.relative_to(root)
        if dest.exists():
            continue
        dest.parent.mkdir(exist_ok=True, parents=True)
        with Image.open(p) as im:
            im.thumbnail((size,size),Image.Resampling.LANCZOS)
            im.save(dest)
