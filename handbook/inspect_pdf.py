from pathlib import Path
import json
import pymupdf
from PIL import Image,ImageDraw
root=Path('handbook');doc=pymupdf.open(root/'AssetLens_Project_Handbook.pdf');report=[]
for i,page in enumerate(doc):
    pix=page.get_pixmap(matrix=pymupdf.Matrix(1.1,1.1),alpha=False);pix.save(root/'qa'/f'page-{i+1:02d}.png')
    blocks=page.get_text('blocks');clipped=[list(b[:4]) for b in blocks if b[0]<20 or b[2]>page.rect.width-20 or b[1]<10 or b[3]>page.rect.height-10]
    report.append(dict(page=i+1,characters=len(page.get_text()),outside_safe_bounds=clipped))
for start in range(0,len(doc),6):
    sheet=Image.new('RGB',(3*400,2*585),'#dce2e9');draw=ImageDraw.Draw(sheet)
    for offset in range(min(6,len(doc)-start)):
        im=Image.open(root/'qa'/f'page-{start+offset+1:02d}.png');im.thumbnail((390,555));x=offset%3*400;y=offset//3*585;sheet.paste(im,(x,y));draw.text((x+8,y+559),str(start+offset+1),fill='black')
    sheet.save(root/'qa'/f'contact-{start//6+1}.jpg')
(root/'qa/report.json').write_text(json.dumps(dict(pages=len(doc),page_checks=report),indent=2));print('Pages',len(doc));print('Sparse pages',[(r['page'],r['characters']) for r in report if r['characters']<200]);print('Outside safe bounds',[(r['page'],len(r['outside_safe_bounds'])) for r in report if r['outside_safe_bounds']])
