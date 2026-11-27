from PIL import Image, ImageDraw
from pathlib import Path
root = Path(__file__).resolve().parent
import sys
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'AppIcon.iconset'
out.mkdir(exist_ok=True)

def icon(size):
    scale = 4
    s = size * scale
    im = Image.new('RGBA', (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r = int(s * 0.225)
    # layered blue gradient approximation
    steps = 96
    x0, y0, x1, y1 = int(s*.08), int(s*.08), int(s*.92), int(s*.92)
    for i in range(steps):
        t = i/(steps-1)
        col = (int(38+24*t), int(112+42*t), int(238+8*t), 255)
        inset = int((y1-y0)*t/steps/2)
        d.rounded_rectangle((x0, y0+inset, x1, y1-inset), radius=r, fill=col)
    d.rounded_rectangle((x0,y0,x1,y1), radius=r, fill=(36,116,244,255))
    # white downward compression arrow
    cx=s//2
    top=int(s*.25); bottom=int(s*.62); shaft=int(s*.115); headw=int(s*.34); heady=int(s*.48)
    d.rounded_rectangle((cx-shaft//2,top,cx+shaft//2,heady), radius=shaft//3, fill=(255,255,255,245))
    d.polygon([(cx-headw//2,heady),(cx+headw//2,heady),(cx,bottom)], fill=(255,255,255,245))
    # compact base line
    bw=int(s*.36); bh=int(s*.045); by=int(s*.73)
    d.rounded_rectangle((cx-bw//2,by,cx+bw//2,by+bh), radius=bh//2, fill=(255,255,255,220))
    im = im.resize((size,size), Image.Resampling.LANCZOS)
    return im

for sz in [16,32,64,128,256,512,1024]:
    icon(sz).save(out / f'icon_{sz}x{sz}.png')
    if sz in [16,32,128,256,512]:
        icon(sz*2).save(out / f'icon_{sz}x{sz}@2x.png')
print(out)
