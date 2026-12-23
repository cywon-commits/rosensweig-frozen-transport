"""Linear dipolar threshold along the 30- and 40-deg loops in a grain rotated by theta (used by script 31)."""
import numpy as np,csv
src=open('09_loop_design.py').read().split('# linear threshold vs radius')[0]; exec(src)
rows=[]
for rho in (30,40):
    for th in (0,5,10,15,17.5,20,22.5,25,30):
        # grain rotated by th = unrotated grain driven by a loop centred at -th
        lc,km,dl=along_loop(small_loop(np.pi/2,np.radians(-th),np.radians(rho),T=300,sense=-1),step=2)
        rows.append([rho,th,round(float(lc.min()),4),round(float(np.mean(lc<.1)),3),round(float(np.mean(lc<.2)),3),round(float(np.mean(lc<.3)),3),round(float(dl.min()),2)]); print(rows[-1],flush=True)
csv.writer(open('../data/loop_threshold_vs_grain.csv','w',newline='')).writerows([['loop_radius_deg','grain_theta_deg','Lambda_c_min_along_loop','loop_fraction_unstable_at_0.1','at_0.2','at_0.3','closest_lens_deg']]+rows)
