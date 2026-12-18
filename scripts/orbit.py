"""Render the profile loop with Python 3, numpy and Pillow."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFont, ImageDraw

W,H = 224,46
cw,ch = 7,12
font = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc', 12)
chars = " .:;-~=+!*ox%#&@"
tiles = []
for c in chars:
    tile = Image.new("L",(cw,ch))
    ImageDraw.Draw(tile).text((3.5,5),c,font=font,fill=255,anchor="mm",stroke_width=0)
    tiles.append(np.asarray(tile))
tiles = np.array(tiles)/255
y,x = np.mgrid[:H,:W]
x,y = (x-W/2+.5)*cw*.714,(y-H/2+.5)*ch*.714
x,y = .994*x-.11*y,.11*x+.994*y
r = np.hypot(x,y)
a = np.arctan2(y,x)
rng = np.random.default_rng(42)
stars = (rng.random(x.shape)<.033)*rng.uniform(.06,.28,x.shape)
phase = rng.uniform(0,2*np.pi,x.shape)
# Invert the projected rings along each ray. The far side curves over the shadow.
layers = []
for side in [-1,1]:
    def height(R):
        return .067*R*np.sqrt(np.maximum(0,1-(x/R)**2)) + (102 if side==-1 else 76)*np.exp(-1.1*(x/(108+.105*R))**2)
    # Trace the arcs from the rim outwards.
    for R in np.arange(120,501,5):
        h = height(R)
        mask = (abs(x)<R)*np.exp(-((y-side*h)/6.5)**2)
        theta = np.arccos(np.clip(x/R,-1,1))*side
        layers.append((mask*(120/R)**1.04,theta,R))
def frame(t):
    disk = np.zeros_like(x)
    for mask,theta,R in layers:
        p = theta+R*.047
        v = .58+.25*np.sin(4*p-2*t)+.18*np.sin(9*p-t*3+R*.13)+.14*np.sin(15*p-t*5)
        disk = np.maximum(disk,mask*v)
    # Near side of the disk passes in front of the silhouette.
    d = np.hypot(x,(y+10)/.081)
    b = np.arctan2((y+10)/.081,x)
    q = b+.036*d
    front = (.59+.24*np.sin(4*q-2*t)+.17*np.sin(8*q-3*t)+.13*np.sin(15*q-5*t)) * np.minimum(1,(155/d)**1.45)
    front *= (y>-10)*(d>109)
    ring = np.exp(-((r-86)/8)**2)*(.72+.21*np.sin(3*a-t))
    light = np.maximum.reduce([ring,disk,front])*(1-.35*x/380)
    light += .52*np.exp(-((y-1)/5)**2)*np.exp(-(x/365)**2)
    light += .12*np.exp(-abs(r-91)/30)*(r>84)
    light += stars*(.77+.23*np.sin(phase+t))*(r>103)
    level = np.clip(light*1.33,0,1)
    glyph = tiles[np.rint(level*15).astype(int)]
    ink = glyph*(.35+.65*level[:,:,None,None]**.6)
    pixels = np.rint(ink.transpose(0,2,1,3).reshape(H*ch,W*cw)*31).astype('uint8')
    im = Image.fromarray(pixels)
    im.putpalette(palette)
    return im

palette = np.stack([np.interp(np.arange(32)*2,[0,12,30,48,63],c) for c in zip(
    (8,11,20),(55,68,119),(99,125,249),(86,224,255),(245,255,255))],axis=1).astype('uint8').tobytes()
if __name__ == '__main__':
    out = Path(__file__).resolve().parents[1]/'assets/orbit.gif'
    frames = [frame(t) for t in np.arange(80)*2*np.pi/80]
    frames[0].save(out,save_all=True,append_images=frames[1:],duration=80,loop=0,optimize=False)
