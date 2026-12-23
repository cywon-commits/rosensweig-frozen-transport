"""Do permanently stalled colloids sit at isolated dislocations or at grain boundaries? (KZ pattern mu = 1e-3, seed 0)"""
# where the permanently stalled non-interacting colloids of the 30 and 40 deg loops sit: isolated dislocations or boundaries
import sys,importlib.util,numpy as np
sys.path.insert(0,'.')
s=importlib.util.spec_from_file_location('m29','29_core_equilibrium.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
from frt import sh
from scipy.spatial import cKDTree
a=m.a;Lb=512*np.pi/4;u=np.load(m.CACHE/'sh_g1.0_mu0.001_s0.npz')['u']
P=np.mod(sh.peaks(u,np.pi/4),Lb);z=sh.coordination(P,Lb);bad=P[z!=6];t=cKDTree(bad,boxsize=Lb)
lab=-np.ones(len(bad),int);k=0
for i in range(len(bad)):      # clusters of defects linked within 2.5 a
    if lab[i]<0:
        st=[i];lab[i]=k
        while st:
            for j in t.query_ball_point(bad[st.pop()],2.5*a):
                if lab[j]<0: lab[j]=k;st.append(j)
        k+=1
size=np.bincount(lab);print('defect clusters',k,'isolated pairs',np.sum(size==2),'cones in clusters >2:',np.sum(size[size>2]),'of',len(bad))
for rho in (30,40):
    raw=np.fromfile(m.CACHE/f'loop{rho}_none_f0.75.bin','<f8');n=raw.size//120;W=raw.reshape(30,2,n,2);D=W[:,1]
    st=np.hypot(*np.moveaxis(np.diff(D,axis=0),-1,0))/a<.5;perm=st[-10:].all(0);d,i=t.query(np.mod(W[-1,0][perm],Lb));c=size[lab[i]]
    print(rho,'permanent',perm.sum(),'near(<1.5a) isolated pair',np.sum((d<1.5*a)&(c==2)),'near larger cluster',np.sum((d<1.5*a)&(c>2)),'elsewhere',np.sum(d>=1.5*a))
