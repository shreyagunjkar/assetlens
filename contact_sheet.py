from PIL import Image,ImageDraw
from pathlib import Path
import json
rows=[json.loads(x) for x in open('data/queries.jsonl') if '"image"' in x][:24]
out=Image.new('RGB',(6*180,4*205),'white'); d=ImageDraw.Draw(out)
for i,r in enumerate(rows):
    im=Image.open(r['image']).convert('RGB'); im.thumbnail((170,170)); x=i%6*180;y=i//6*205;out.paste(im,(x,y)); d.text((x,y+174),r['category'][:24],fill='black')
Path('results').mkdir(exist_ok=True); out.save('results/render-contact-sheet.jpg')
