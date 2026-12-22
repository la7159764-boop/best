import json
from surface import *
def build(d,dense):
    mats=[hair_material('发芯 · 深栗',.964,.162,.422),hair_material('主发 · 黑茶棕',.936,.208,.368),hair_material('表层 · 细棕',.888,.258,.344)]
    records=[]
    for f,name in [('under','内层'),('main','外层'),('silk','折光层'),('edge','轮廓短发'),('fly','游离细发'),('fringe','刘海'),('fringe_light','额角轻发'),('whorl','后脑交错层'),('veil','发旋与细丝'),('fringe_wisp','额前碎发')]:
        a=np.load(W/(f+'.npz'))
        P=a['P'];R=a['R'];m=mats[int(a['mat'])]
        if not dense and f in ['main','silk','under']:
            P=P[::2];R=R[::2]*1.67
        o=curves(name,P,R,m,'04  肩发 · 独立曲线')
        records.append([name,len(P),P.shape[1]])
    print('Hair',records,flush=True)
    if dense:(W/'strands.json').write_text(json.dumps(records,ensure_ascii=False),encoding='utf-8')
