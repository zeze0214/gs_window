#!/bin/bash
# Camera + display delay, the "flash test" (report Section 6.3 and Table 5).
# Stops the demo, then switches the whole screen between white and black 60 times, every 0.5 s, by writing to the
# framebuffer /dev/fb0. A thread reads the webcam (index 2 in cv2.VideoCapture below; 1280x720 MJPG, 30 fps) and
# time-stamps every frame. For each switch, the delay is the time until a webcam frame shows the new brightness.
# Prints the median, mean, minimum and p95 over all 60 switches, and separately for the switches to white and to
# black. The B64 line is a small JPEG of the white and the black screen as the webcam saw them, to check that the
# webcam faces the screen. Starts the demo again at the end.
# Needs passwordless sudo (systemctl, /dev/fb0).
# Usage (on the board, with the webcam facing the monitor): bash flash_test.sh
sudo -n systemctl stop gs-window.service; sleep 2
cat /sys/class/graphics/fb0/{virtual_size,bits_per_pixel,stride} | tr '\n' ' '; echo 0 | sudo -n tee /sys/class/graphics/fb0/blank >/dev/null; echo
cd ~ && sudo -n ~/qai/bin/python - <<'PY' 2>&1 | grep -v -iE "warn|^$"
import mmap,time,threading,numpy as np,cv2,base64,os
st=int(open('/sys/class/graphics/fb0/stride').read());h=int(open('/sys/class/graphics/fb0/virtual_size').read().split(',')[1])
fd=os.open('/dev/fb0',os.O_RDWR);mm=mmap.mmap(fd,st*h);fb=np.frombuffer(mm,np.uint8)
c=cv2.VideoCapture(2,cv2.CAP_V4L2);c.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'));c.set(3,1280);c.set(4,720);c.set(5,30)
F=[];run=[1];snap={}
def cam():
  while run[0]:
    ok,f=c.read();t=time.monotonic()
    if ok:F.append((t,cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(64,36),interpolation=cv2.INTER_AREA).astype(np.float32)));snap['f']=f
th=threading.Thread(target=cam);th.start()
def put(v):fb[:]=v;return time.monotonic()
sn=[]
for v in (255,0):put(v);time.sleep(1.5);sn.append(cv2.resize(snap['f'],(240,135)))
T=[]
for i in range(30):
  T.append((put(255),1));time.sleep(0.5);T.append((put(0),0));time.sleep(0.5)
time.sleep(0.5);run[0]=0;th.join()
ft=np.array([f[0] for f in F]);im=np.stack([f[1] for f in F]);t0=T[0][0]
on=np.zeros(len(F),bool)
for t,v in T: on[ft>t+0.2]=v
sel=ft>t0
d=im[sel&on].mean(0)-im[sel&~on].mean(0);m=d>np.percentile(d,80)
L=im[:,m].mean(1);lo,hi=L[sel&~on].mean(),L[sel&on].mean();thr=(lo+hi)/2
print("fps %.1f"%(len(F)/(ft[-1]-ft[0])),"levels black %.0f white %.0f"%(lo,hi))
R={1:[],0:[]}
for t,v in T:
  k=np.where((ft>t)&(ft<t+0.4))[0];hit=[j for j in k if (L[j]>thr)==bool(v)]
  if hit:R[v].append(1e3*(ft[hit[0]]-t))
q=lambda x:"n %d med %.1f mean %.1f min %.1f p95 %.1f"%(len(x),np.median(x),np.mean(x),np.min(x),np.percentile(x,95))
print("all",q(np.array(R[1]+R[0])));print("to white",q(np.array(R[1])));print("to black",q(np.array(R[0])))
ok,j=cv2.imencode('.jpg',np.hstack(sn),[cv2.IMWRITE_JPEG_QUALITY,55]);print("B64",base64.b64encode(j.tobytes()).decode())
PY
sudo -n systemctl start gs-window.service; sleep 1; systemctl is-active gs-window.service
