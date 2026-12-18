import json
from pathlib import Path
from PIL import Image,ImageDraw
rows=[json.loads(x) for x in Path('data/assets.jsonl').read_text().splitlines()]
categories=['chair','armchair','table_lamp','vase','guitar','race_car']
selected=[]
for category in categories:
    selected += [r for r in rows if r['categories'][0]==category][:4]
canvas=Image.new('RGB',(1200,4*210),'#e9edf2');draw=ImageDraw.Draw(canvas)
for i,r in enumerate(selected):
    x=i%6*200;y=i//6*210;im=Image.open(r['image']);im.thumbnail((190,170));canvas.paste(im,(x,y));draw.text((x,y+175),f'{i} {r["categories"][0]}',fill='black')
canvas.save('results/featured-candidates.jpg')
Path('results/featured-candidates.json').write_text(json.dumps(selected))
