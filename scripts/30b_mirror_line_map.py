"""Arrival modes of the model core along the mirror line x = 1/6 (S stacked, M merged); needs cache/core_arrivals of script 30."""
import sys; sys.path[:0]=['../src']
import numpy as np, subprocess
from frt.model import A1,G,A_LAT
from frt.transport import small_loop
def modes(jobs,rho,model=0,T=600):   # jobs: (x,psi,xi)
    L=small_loop(np.pi/2,0,np.radians(rho),T=T,sense=-1); fn=f'/tmp/l{rho}_{T}'; np.asarray(L).astype('<f8').tofile(fn)
    s='\n'.join('%.8f %.8f %f %d'%(*(x*A1+p*G[1]),xi,model) for x,p,xi in jobs)
    o=subprocess.run(['../cache/core_arrivals',str(len(L)),'25','5',fn],input=s,text=True,capture_output=True).stdout
    r=[]
    for l in o.splitlines():
        v=[float(q) for q in l.split()]; pr=[int(v[1+4*k]) for k in range(5)]; co=[int(v[2+4*k]) for k in range(5)]
        r.append('S' if co[-1]>=10 else 'M' if pr==[1,2,3,4,5] or pr==[0,1,2,3,4] else '-' if pr[-1]==0 else '?')
    return r
P4=np.linspace(-2*np.pi,2*np.pi,25)[:-1]
import csv
rows=[]
for xi in (1.5,2.5):
    for rho in (12,20,25,30,35,40):
        r=modes([(1/6,p,xi) for p in P4],rho); rows+=[[xi,rho,round(p,4),m] for p,m in zip(P4,r)]
        print(xi,rho,''.join(r),flush=True)
csv.writer(open('../data/core_modes_mirror_line.csv','w',newline='')).writerows([['core_xi','loop_radius_deg','psi4_on_mirror_line_x_1/6','arrival_mode']]+rows)
