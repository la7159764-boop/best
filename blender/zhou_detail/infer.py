from pathlib import Path
import os, sys, json
ROOT = Path(__file__).resolve().parents[2]
CHEN_W = ROOT / 'artifacts' / 'chen-detail'
WORK = ROOT / 'artifacts' / 'zhou-detail'
WORK.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(CHEN_W / 'GNM'), str(CHEN_W / 'libs')]
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from gnm.shape import gnm_numpy
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from PIL import Image
import numpy as np

src = Path(os.environ.get('ATY_PHOTOS', ROOT / 'reference-inputs')) / 'stu-postgrad-intern.png'
d = gnm_numpy.GNM.from_custom_file(str(CHEN_W / 'gnm_head.npz'))
m = landmarks.LandmarkModel.from_custom_dir(str(CHEN_W / 'glr'))
bare = '--bare' in sys.argv
if bare:
    src = Path(__file__).with_name('diffuse_reference.png')
im = np.array(Image.open(src).convert('RGB'))
boxes = iterative_detector.IterativeDetector(model=m).predict_from_image(im)
print('ROI', boxes, flush=True)
roi = m.roi_from_box(boxes[0])
pts = m.predict_from_image(im, roi=roi)
idx = np.array(json.loads((CHEN_W / 'glr_metadata.json').read_text(encoding='utf8'))['signatures'][0]['tasks'][0]['landmarks']['landmark_indices'])
pos = pts.image_coordinates[0]
print(pos.shape, pos.min(0), pos.max(0), np.quantile(pts.image_sigmas, [0, .25, .5, .75, .9, .99, 1]), flush=True)
np.savez(WORK / ('glr-clear.npz' if bare else 'glr-pred.npz'), ids=idx, xy=pos, sigma=pts.image_sigmas[0])
print('Head geometry', d.identity_dim, d.expression_dim, flush=True)
