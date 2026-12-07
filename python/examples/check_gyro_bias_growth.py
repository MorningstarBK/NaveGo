"""Check that a constant 1 deg/h gyro bias gives ~t^3 position error (X/Y) and a tiny one on Z. Run from python/."""
import sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from pynavego.sim import generate_ground_trajectory, true_imu_from_trajectory
from pynavego.fusion import initial_state
from pynavego.ins import ins_step
from pynavego.earth import radius
ref=generate_ground_trajectory(); true=true_imu_from_trajectory(ref)
eps=np.deg2rad(1.0)/3600
def run(bias):
    s=initial_state(ref,att_err_deg=(0,0,0)); N=len(ref.t); out=np.zeros(N)
    for k in range(N-1):
        s,_=ins_step(s,true.wb[k]+bias,true.fb[k],ref.t[k+1]-ref.t[k])
        RM,RN=radius(ref.lat[k+1])
        out[k+1]=np.hypot((s.lat-ref.lat[k+1])*(RM+ref.h[k+1]),(s.lon-ref.lon[k+1])*(RN+ref.h[k+1])*np.cos(ref.lat[k+1]))
    return out
for name,b in (("X",[eps,0,0]),("Y",[0,eps,0]),("Z",[0,0,eps])):
    e=run(np.array(b)); t=ref.t
    i1,i2=np.searchsorted(t,[200,440])
    slope=np.log(e[i2]/e[i1])/np.log(t[i2]/t[i1])
    print(f"gyro {name} bias 1 deg/h: err@100s={e[10000]:.2f} @220s={e[22000]:.2f} @440s={e[-1]:.2f} m; slope(200..440s)={slope:.2f}; g*eps*t^3/6={9.8*eps*440**3/6:.0f} m")
