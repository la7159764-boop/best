"""Articulation inventory, not a count of independent rotational DOFs.
Paired facets are separate; compound joints share the same animation driver.
Fixed, constrained and mobile connections use the same stable anatomical IDs.
"""
import json
from pathlib import Path


def inventory():
    links=[]
    def link(name,a,b,control,kind='coupled'):
        links.append(dict(joint=name,a=a,b=b,driver=control,mode=kind))

    for i in range(1,6):
        link('lumbar disc','L'+str(i),('L'+str(i+1) if i<5 else 'sacrum'),'L'+str(i))
    levels=['C'+str(i) for i in range(1,8)]+['T'+str(i) for i in range(1,13)]+['L'+str(i) for i in range(1,6)]+['sacrum']
    for i in range(1,19):
        link('intervertebral disc',levels[i],levels[i+1],levels[i])
    link('median atlantoaxial','C1','C2','C1')
    link('sacrococcygeal','sacrum','coccyx','root','limited')
    link('pubic symphysis','hip.L','hip.R','root','limited')
    link('manubriosternal','manubrium','sternum','T4','limited')
    link('xiphisternal','sternum','xiphoid','T9','fixed')
    link('sagittal','parietal.L','parietal.R','head','fixed')
    for pair in ('ethmoid frontal','ethmoid sphenoid','ethmoid vomer','sphenoid occipital',
                 'sphenoid frontal','sphenoid vomer','maxilla.L maxilla.R','nasal.L nasal.R',
                 'palatine.L palatine.R'):
        link('craniofacial',*pair.split(),'head','fixed')

    for side in ('.L','.R'):
        def local(name,a,b,control,kind='coupled'):
            link(name,a+side,b+side,control+side,kind)
        link('atlanto-occipital'+side,'occipital','C1','head')
        link('lateral atlantoaxial'+side,'C1','C2','C1')
        for a,b in zip(levels[1:],levels[2:]):
            link('facet'+side,a,b,a)
        for pair in ('parietal frontal','parietal occipital','parietal sphenoid','temporal occipital',
                     'temporal sphenoid','nasal frontal','nasal ethmoid','maxilla frontal','maxilla ethmoid',
                     'maxilla vomer','lacrimal frontal','lacrimal ethmoid','zygomatic frontal','zygomatic sphenoid',
                     'palatine sphenoid','palatine ethmoid','palatine vomer','concha ethmoid'):
            a,b=pair.split()
            link('craniofacial',a+side,b,'head','fixed')
        for pair in ('temporal parietal','temporal zygomatic','zygomatic maxilla','nasal maxilla',
                     'maxilla lacrimal','maxilla palatine','maxilla concha','lacrimal concha','palatine concha'):
            a,b=pair.split()
            link('craniofacial',a+side,b+side,'head','fixed')
        link('temporomandibular','temporal'+side,'mandible','jaw')
        link('incudomalleolar','incus'+side,'malleus'+side,'head','limited')
        link('incudostapedial','incus'+side,'stapes'+side,'head','limited')
        for i in range(1,9):
            for jaw,driver in [('maxilla','head'),('mandible','jaw')]:
                link('gomphosis',jaw+side if jaw=='maxilla' else jaw,jaw+' tooth '+str(i)+side,driver,'fixed')
        for i in range(1,13):
            rib='Rib'+str(i)+side
            link('costovertebral',rib,'T'+str(i),rib)
            if i<=10: link('costotransverse',rib,'T'+str(i),rib)
            link('costochondral',rib,'cartilage'+str(i)+side,rib,'fixed')
            if i<=7: link('sternocostal','cartilage'+str(i)+side,'manubrium' if i==1 else 'sternum',rib,'fixed' if i==1 else 'coupled')
            if 6<=i<=9: link('interchondral','cartilage'+str(i)+side,'cartilage'+str(i+1)+side,rib)
        link('sternoclavicular','manubrium','clavicle'+side,'clavicle'+side)
        local('acromioclavicular','clavicle','scapula','shoulder01')
        local('glenohumeral','scapula','humerus','upperarm01')
        local('humeroulnar','humerus','ulna','lowerarm01')
        local('humeroradial','humerus','radius','lowerarm01')
        local('proximal radioulnar','radius','ulna','lowerarm01')
        local('distal radioulnar','radius','ulna','lowerarm02')
        local('radiocarpal','radius','proximal carpal row','wrist')
        for pair in ('scaphoid lunate','lunate triquetrum','triquetrum pisiform',
                     'trapezium trapezoid','trapezoid capitate','capitate hamate',
                     'scaphoid trapezium','scaphoid trapezoid','scaphoid capitate',
                     'lunate capitate','triquetrum hamate'):
            a,b=pair.split()
            local('intercarpal',a,b,b,'limited')
        for i,a in enumerate(('trapezium','trapezoid','capitate','hamate','hamate'),1):
            local('carpometacarpal',a,'MC'+str(i),'finger1-1' if i==1 else 'metacarpal'+str(i-1))
            if i>2: local('intermetacarpal','MC'+str(i-1),'MC'+str(i),'metacarpal'+str(i-1),'limited')
        link('sacroiliac','sacrum','hip'+side,'pelvis'+side,'limited')
        local('hip','hip','femur','upperleg01')
        local('tibiofemoral','femur','tibia','lowerleg01')
        local('patellofemoral','femur','patella','lowerleg01')
        local('proximal tibiofibular','tibia','fibula','lowerleg01','limited')
        local('distal tibiofibular','tibia','fibula','lowerleg02','limited')
        local('talocrural','ankle mortise','talus','foot')
        for pair in ('talus calcaneus','talus navicular','calcaneus cuboid','navicular medial',
                     'navicular intermediate','navicular lateral','medial intermediate',
                     'intermediate lateral','lateral cuboid'):
            a,b=pair.split()
            local('intertarsal',a,b,b)
        for i,a in enumerate(('medial','intermediate','lateral','cuboid','cuboid'),1):
            local('tarsometatarsal',a,'MT'+str(i),'MT'+str(i))
            if i>=3: local('intermetatarsal','MT'+str(i-1),'MT'+str(i),'MT'+str(i),'limited')
        for limb,prefix in [('finger','MC'),('toe','MT')]:
            for i in range(1,6):
                start=prefix+str(i)
                for j in range(1,3 if i==1 else 4):
                    dest=limb+str(i)+'-'+str(j)
                    driver=limb+str(i)+'-'+str(j+int(i==1 and limb=='finger'))
                    local(('MCP' if limb=='finger' else 'MTP') if j==1 else ('IP' if i==1 else 'PIP' if j==2 else 'DIP'),start,dest,driver)
                    start=dest
    assert len({(r['joint'],r['a'],r['b']) for r in links})==len(links)
    return links


if __name__=='__main__':
    records=inventory()
    print(len(records))
    Path('blender/articulations.json').write_text('[\n'+',\n'.join(json.dumps(r) for r in records)+'\n]\n',encoding='utf8')
