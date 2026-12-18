"""Run with Python, Pillow, numpy, macOS fonts and ffmpeg."""
import numpy as np
from numpy import sin,cos,pi
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import subprocess as sp
import sys
out=Path(__file__).resolve().parents[1]/'assets'
W,H=1120,672
base='/System/Library/Fonts/'
def font(s,b=False):
    return ImageFont.truetype(base+('Supplemental/Arial Bold.ttf' if b else 'Menlo.ttc'),s)
mono=font(16)
small=font(13)
title=font(98,True)
white=(239,244,249)
bg=(7,10,16)
colors=[(66,244,208),(173,138,255),(255,114,57)]
labels=[('Genome','Classifier','ml-hackathon-bacteria','5 classes   /   0.978 macro-F1'),
        ('Spot the','Bot','spot-the-bot-maltese','Maltese   /   Human vs. LSTM'),
        ('MLCore','C++','mlcore-cpp','C++17   /   Gradient boosting')]
rng=np.random.default_rng(16)
N=3450
u=rng.random(N)
v=rng.random(N)
w=rng.random(N)
noise=rng.normal(size=(3,N))
twist=rng.uniform(-pi,pi,N)
def rotate(x,z,t):
    return x*cos(t)-z*sin(t),x*sin(t)+z*cos(t)
def shape(i,t):
    if i==0:
        y=(u-.5)*930
        a=y*.015+t*4.9
        r=np.where(v<.62,np.sign(w-.5)*133,(w-.5)*254)
        a=np.where(v<.62,a,np.round(y/23)*23*.015+t*4.9)
        y=np.where(v<.62,y,np.round(y/23)*23)
        x,z=r*cos(a),r*sin(a)
        x,y=rotate(x,y,.42)
        return np.array([x,y,z])+noise*np.where(v<.62,10,2)
    if i==1:
        a=u*2*pi
        b=v*2*pi+4*t
        radius=173+73*cos(a*3+2*t)+44*cos(b)
        x,z=radius*cos(a*2),radius*sin(a*2)
        y=105*sin(3*a+2*t)+44*sin(b)
        x,z=rotate(x,z,1.9*t)
        y,z=rotate(y,z,.83+.4*sin(t*4))
        return np.array([x,y,z])+noise*5
    depth=np.floor(u**.72*7).astype(int)
    x,y,z=np.zeros((3,N))
    y+=264
    for j in range(7):
        part=np.where(depth==j,v,(depth>j)*1.)
        angle=1.6*t+j*2.37
        side=np.where((w*2**j)%1<.5,-1,1)
        radius=part*side*142*(.78**j) if j else 0
        x+=radius*cos(angle)
        z+=radius*sin(angle)
        y-=part*(106-j*10)
    x,y=rotate(x,y,-.15)
    return np.array([x,y,z])*.84+noise*np.where(v>.86,7,2)
def smooth(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)
chars=' .:+*x#@ACGT01<>'
cw,ch=7,12
atlas=[]
for c in chars:
    im=Image.new('L',(cw,ch))
    ImageDraw.Draw(im).text((3.5,5),c,font=font(12),fill=255,anchor='mm')
    atlas.append(np.asarray(im))
atlas=np.array(atlas)/255
def gradient(c):
    return np.array([np.interp(np.arange(32),[0,6,21,31],p) for p in zip(bg,np.array(c)*.31,c,white)]).T.astype('uint8')
pal=np.vstack([gradient(c) for c in colors]+[gradient(white)])
def frame(time):
    i=int(time)%3
    t=time%1
    k=smooth((t-.78)/.22)
    xyz=shape(i,t)
    if k:
        xyz=xyz*(1-k)+shape((i+1)%3,t-1)*k
        xyz+=sin(k*pi)*np.array([180*cos(twist+4*k),155*sin(twist+4*k),100*w])
    x,y,z=xyz
    zoom=990/(990-z)*(1+.09*sin(t*4))
    X=np.floor((803+zoom*x)/cw).astype(int)
    Y=np.floor((335+zoom*y)/ch).astype(int)
    valid=(X>=64)&(X<160)&(Y>=0)&(Y<56)
    light=np.clip((.65+z/500+.12*sin(30*u+11*t))*smooth((X-66)/12),.04,1)
    if i==2:
        light*=.13+.87*smooth((t*1.6-u+.15)*7)
    grid=np.zeros((56,160),dtype=int)
    indices=np.argsort(light)
    indices=indices[valid[indices]]
    grid[Y[indices],X[indices]]=indices+1
    ids=grid-1
    L=light[ids]*(grid>0)
    ranks=np.clip((L*7).astype(int),1,7)
    dna=8+((u[ids]*327%1)*4).astype(int)
    tree=np.where(v[ids]>.86,6,12+(w[ids]*2).astype(int))
    hue_id=np.where(w[ids]<k,(i+1)%3,i)
    code=np.choose(hue_id,[dna,ranks,tree])
    glyph=np.where(L<.37,ranks,code)
    ink=atlas[glyph]*L[:,:,None,None]
    pixels=(ink.transpose(0,2,1,3).reshape(H,W)*31).round().astype('uint8')
    hue=np.repeat(np.repeat(hue_id,ch,0),cw,1)
    im=Image.fromarray((pixels+32*hue).astype('uint8'))
    im.putpalette(pal.tobytes())
    im=im.convert('RGB')
    d=ImageDraw.Draw(im)
    for yy in range(48,H,72):
        for xx in range(48,W,72):
            if xx>485:d.point((xx,yy),fill=(59,74,89))
    j=(i+int(k>.5))%3
    c=colors[j]
    a,b,repo,desc=labels[j]
    d.text((48,38),'m1cch',font=font(34,True),fill=white)
    d.text((178,53),'/   SELECTED WORK',font=small,fill=(147,160,174))
    offset=int((k if k<=.5 else k-1)*110)
    fade=1-2*min(k,1-k)
    def mix(color):
        return tuple(np.round(np.array(bg)*(1-fade)+np.array(color)*fade).astype(int))
    d.text((50,160-offset),f'0{j+1}   /   {repo}',font=mono,fill=mix(c))
    for n,line in enumerate((a,b)):
        pos=42
        for letter in line:
            d.text((pos,196+n*91-offset),letter,font=title,fill=mix(white if not n else c))
            pos+=title.getlength(letter)-5
    d.text((50,431-offset),desc,font=font(19),fill=mix((196,209,221)))
    for n in range(3):
        left=50+n*121
        d.rectangle((left,602,left+108,605),fill=(42,50,62))
        if n<=i:
            d.rectangle((left,602,left+int(108*(t if n==i else 1)),605),fill=colors[n])
    return im
if __name__=='__main__':
    if 'preview' in sys.argv:
        for i in range(3): frame(i+.55).resize((720,432)).save(f'/tmp/check{i}.png')
    else:
        p=sp.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1120x672','-r','30','-i','-','-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'reel.mp4')],stdin=sp.PIPE)
        frames=[]
        palette=Image.new('P',(1,1))
        palette.putpalette(pal.reshape(4,32,3)[:,[0,4,8,12,16,20,25,31]].tobytes())
        for n in range(360):
            im=frame(n/120)
            p.stdin.write(im.tobytes())
            if n%2==0:
                frames.append(im.quantize(palette=palette,dither=0))
        p.stdin.close()
        assert p.wait()==0
        frames[0].save(out/'reel.gif',save_all=True,append_images=frames[1:],duration=[70,60,70]*60,loop=0,optimize=False)
