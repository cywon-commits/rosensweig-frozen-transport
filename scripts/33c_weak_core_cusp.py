"""Check of the weak-core analytic cusp (notes 5.32): trap at distance a/pi from the core on the valley of the surviving wave,
field on the mirror great circle with arg c2 = psi + 4/sqrt3; solved with the full model for xi = 400 ... 10."""
import sys; sys.path.insert(0,'.')
import importlib.util
sp_=importlib.util.spec_from_file_location('m33','33_core_cusp.py');m=importlib.util.module_from_spec(sp_);sp_.loader.exec_module(m)
import numpy as np
a=m.a
for psi in (0.0,1.0):
    for xi in (400,100,30,10):
        for tau in ((np.pi-psi-4/np.sqrt(3))/2,(np.pi-psi-4/np.sqrt(3))/2+np.pi/2*0+np.pi):
            el=np.arcsin(np.sin(tau)); az=np.radians(120) if np.cos(tau)>0 else np.radians(-60)
            R=4/np.sqrt(3)*m.G[1]
            p,res,tr=m.solve([R[0],R[1],az,el],1/6,psi,xi)
            H=np.array([np.cos(p[3])*np.cos(p[2]),np.cos(p[3])*np.sin(p[2]),np.sin(p[3])])
            print(psi,xi,'guess',np.round(np.degrees([az,el]),1),'->',np.round(np.degrees(p[2:]),2),'R.G2',round(float(p[:2]@m.G[1]),3),'R.a1hat',round(float(p[:2]@m.A1/a),3),'H.a1hat',round(float(H[:2]@m.A1/a),4),'res',res<1e-9,'tr',round(tr,4))
