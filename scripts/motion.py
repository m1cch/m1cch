"""One-minute loop. Requires NumPy, OpenCV, Pillow and ffmpeg."""
import numpy as np, cv2, sys, subprocess
from numpy import sin,cos,pi
from PIL import Image
from pathlib import Path
out=Path(__file__).resolve().parents[1]/'assets'
cv2.setNumThreads(2)
N=5760
n=np.arange(N)
rng=np.random.default_rng(16)
u,v,w=rng.random((3,N))
h,j,l=rng.standard_normal((3,N))
tau=2*pi
def turn(x,y,a):
    return x*cos(a)-y*sin(a),x*sin(a)+y*cos(a)
def ease(t):
    t=np.clip(t,0,1)
    return t**3*(10+t*(6*t-15))
def scene(i,t):
    power=.78+.22*w
    if i==0: # mode. — orbital shells
        a=n*2.399963+t*3
        b=(n%3600)/1800-1
        r=138+9*sin(6*b-7*t)
        x,z=turn(r*np.sqrt(1-b*b),0,a)
        y=b*r
        y,z=turn(y,z,.45*sin(5*t))
        ring=n>=3600
        q=n%9
        R=178+q*19
        A=n//9*tau/240+2*t
        X,Z=turn(R,0,A)
        Y,Z=turn(0,Z,.13+.58*sin(3*t+q*.17))
        X,Y=turn(X,Y,-.37+.49*sin(4*t+q*.15))
        x,y,z=[np.where(ring,P,p) for P,p in zip([X,Y,Z],[x,y,z])]
        power=np.where(ring,.57+.42*cos(A*3-q*.34-t*8),power)
    elif i==1: # sliced dot
        q=n%48
        a=n//48*tau/120+2*t
        x=(q-23.5)*(12+5*sin(6*t))
        r=np.sqrt(1-((q-23.5)/24)**2)*(110+67*cos(q*.28-9*t))
        y,z=turn(r,0,a)
        y+=65*sin(q*.22+t*6)
        x,z=turn(x,z,.55*sin(t*4))
        x,y=turn(x,y,.23*cos(t*4))
    elif i==2: # signal
        q=n%36
        x=(n//36-80)*6.7
        a=q*.105+x*.007-7*t
        y=(90+52*cos(x*.011+t*6))*sin(a)+53*cos(x*.014-4*t)
        z=170*cos(a)
        power=.44+.56*cos(q*.32+x*.013-t*9)**4
    elif i==3: # grain
        a=n*2.39996323+2*t
        R=3.65*np.sqrt(n)
        z=56*cos(.046*R-7*t)+35*sin(a*5+5*t)*sin(R*.013)
        x,y=turn(R,0,a+.36*sin(R*.032-4*t))
        y,z=turn(y,z,.54+.5*cos(t*5))
        x,y=turn(x,y,-.29)
        power=.58+.42*cos(a*8-R*.03+4*t)**2
    elif i==4: # parallel agents
        q=n%12
        a=q*tau/12+t*3
        x=(((n//12)/480+.36*t)%1-.5)*1030
        b=a+2.7*sin(x*.006+3*t)
        r=146*(.54+.53*cos(x*.018-6*t))
        y=r*cos(b)+61*sin(.009*x-4*t)+5*h
        z=r*sin(b)+5*j
        x,y=turn(x,y,-.18)
        power=.57+.43*cos(x*.012-t*10+q)**6
    elif i==5: # braid
        a=n//24*tau/240+1.6*t
        b=n%24*tau/24+3*a+4*t
        r=158+63*cos(3*a+3*t)+31*cos(b)
        x,z=turn(r,0,2*a)
        y=105*sin(3*a+3*t)+31*sin(b)
        x,z=turn(x,z,t*2)
        y,z=turn(y,z,.9+.5*sin(5*t))
    elif i==6: # folded space
        x=(n%120-59.5)*6.3
        y=(n//120-23.5)*8
        k=.5+.46*sin(5*t)
        z=117*k*(abs((x/88+y/220+2*t)%2-1)-.5)+66*sin(y*.016+4*t+x*.007)
        x=x*(1-.32*k)
        y,z=turn(y,z,.64+.48*cos(4*t))
        x,z=turn(x,z,.59*sin(5*t))
        x,y=turn(x,y,-.24)
    elif i==7: # node exchange
        q=n%12
        a=q*tau/12+t*1.6
        X=306*cos(a)
        Y=159*sin(a)
        Z=125*sin(a*3+4*t)
        b=(q+5+(n//12)%3)*tau/12+t*1.6
        s=(u+.66*t)%1
        node=n<2900
        r=24+9*sin(q*2+9*t)
        A=n*2.39996
        B=np.arccos(2*v-1)
        x=np.where(node,X+r*sin(B)*cos(A),X*(1-s)+306*cos(b)*s)
        y=np.where(node,Y+r*sin(B)*sin(A),Y*(1-s)+159*sin(b)*s)
        z=np.where(node,Z+r*cos(B),Z*(1-s)+125*sin(b*3+4*t)*s)
        power=np.where(node,.92,.35+.65*cos(s*pi*2-t*6+q)**32)
        x,y=turn(x,y,-.25)
    elif i==8: # continuous surface
        a=n//32*tau/180+t*2
        d=(n%32-15.5)*6
        b=a*1.5+4*t
        x,y=turn(212+d*cos(b),0,a)
        z=d*sin(b)+60*sin(3*a+5*t)
        y,z=turn(y,z,1.05+.47*cos(4*t))
        x,y=turn(x,y,-.33)
    else: # spiral collapse
        r=390*np.sqrt(u)
        a=n%4*pi/2+r*.018+t*4+35*t/(r+16)+.16*h
        x,y=turn(r,0,a)
        z=18*j+42*sin(2*a+t*4)
        y,z=turn(y,z,1.1+.26*sin(t*5))
        x,y=turn(x,y,-.28)
        power=.94-.55*u
    return np.array([x,y,z])*[.91,.88,1,.87,1,.91,.9,1,.89,1][i],power
colors=np.array([[30,255,102],[46,255,173],[87,219,247],[255,172,78],[255,105,47],[255,179,114],[165,128,255],[125,159,255],[192,173,255],[96,228,245]])
bg=np.array([5,7,12])
def project(sec):
    p=sec/6
    i=int(p)%10
    t=p%1
    I=(i+1)%10
    P,L=scene(i,t)
    k=ease((t-.62)/.38)
    if t>.62:
        Q,M=scene(I,t-1)
        f=ease((t-.62-.085*v)/.295)
        P=P*(1-f)+Q*f
        P[0],P[1]=turn(P[0],P[1],1.3*sin(pi*f))
        P+=np.array([h,j,l])*sin(pi*f)*34
        L=L*(1-f)+M*f
    x,y,z=P
    zoom=1020/(1020-z)
    return x*zoom,y*zoom,np.clip(L*(.86+z/600),.05,1),colors[i]*(1-k)+colors[I]*k
def draw(sec,hd=False):
    x,y,L,c=project(sec)
    S=2 if hd else 1
    H,W=540*S,960*S
    X=((x+480)*S).astype(int)
    Y=((y+270)*S).astype(int)
    ok=(X>=0)&(X<W)&(Y>=0)&(Y<H)
    dots=np.zeros((H,W),np.uint8)
    np.maximum.at(dots,(Y[ok],X[ok]),(L[ok]*241).astype('uint8'))
    if hd:
        glow=cv2.resize(cv2.blur(cv2.resize(dots,(480,270),interpolation=cv2.INTER_AREA),(9,9)),(W,H))
        dots=cv2.dilate(dots,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(4,4)))
        dots=cv2.addWeighted(cv2.GaussianBlur(dots,(3,3),.73),1.2,glow,9,0)
    else:
        dots=cv2.dilate(dots,np.ones((2,2),np.uint8))
    count=256 if hd else 6
    pal=np.array([np.interp(np.linspace(0,255,count),[0,55,164,255],p) for p in zip(bg,c*.43,c,[241,252,255])]).T.astype('uint8')
    if hd:
        return cv2.applyColorMap(dots,pal.reshape(256,1,3))
    im=Image.fromarray(cv2.LUT(dots,((np.arange(256)+22)//45).clip(0,5).astype('uint8')))
    im.putpalette(pal.tobytes())
    return im
if __name__=='__main__':
    if 'preview' in sys.argv:
        sheet=Image.new('RGB',(960,1350))
        for i in range(10):
            im=draw(i*6+1.3)
            sheet.paste(im.resize((480,270),Image.Resampling.LANCZOS),(i%2*480,i//2*270))
        sheet.save('/tmp/scenes.png')
    if 'video' in sys.argv:
        p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','17','-maxrate','6000k','-bufsize','9M','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'motion.mp4')],stdin=subprocess.PIPE)
        for nframe in range(1800):
            p.stdin.write(draw(nframe/30,True).tobytes())
        p.stdin.close()
        assert p.wait()==0
    if 'gif' in sys.argv:
        draw(0).save(out/'motion.gif',save_all=True,append_images=(draw(f*.08) for f in range(1,750)),duration=80,loop=0,optimize=False)
