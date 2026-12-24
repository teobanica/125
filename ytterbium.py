"""Numbers for ytterbium 173 in the tubes of Florence, for equal and for different populations. Speeds in mm/s, lengths in micrometers."""
import numpy as np
from bosons import at,room
from nested import find
hbar=1.054571817e-34; mass=172.9382*1.66053907e-27; hm=hbar/mass*1e9          # hbar/m in (mm/s) micrometer
a3=10.55e-9; w=2*np.pi*25e3; ap=np.sqrt(2*hbar/mass/w); c=4*a3/ap**2/(1-1.4603*a3/ap)*1e-6   # c=m g/hbar^2 in 1/micrometer, with the correction of the confinement
def composition(g):
    """columns: change of the populations in the sounds, normalized to a total change 1; and the share of every sound in the density response"""
    W=g.Z/g.Z[0]; return W-np.vstack([W[1:],0*W[:1]]),g.v*g.Z[0]**2/(2*np.pi*g.M[0])
if __name__=='__main__':
    print('c=%.3f per micrometer, 1/c=%.1f nm, hbar/m=%.4f'%(c,1e3/c,hm)); print('length r_K in nm:',{K:float(round(room(K)/c*1e3,2)) for K in (1,2,3,4,5,6)})
    n1=c/4.8/2; vF=np.pi*hm*n1; print('density per spin state %.3f per micrometer, Fermi speed %.3f mm/s'%(n1,vF))
    for K in range(1,7):
        n=K*n1; x=at('n',n/c,K); b=at('n',n/c,0); l=c/n-room(K); v=lambda u:u*c*hm/2
        print('K=%d gamma=%.2f v_c=%.3f mm/s, v_c/v_F=%.4f, bosons with the same density %.3f, with the room %.3f; ratio to K=1: %.3f'%(K,c/n,v(x['v']),v(x['v'])/vF,v(b['v']),v(at('l',l,0)['v']*(c/n)/l) if l>.05 else np.nan,v(x['v'])/vF))
    n=6*n1
    for p in ((6,5,4,3,2,1),(8,4,2,1,.5,.25),(1.1,1.05,1,.95,.9,.85)):
        p=np.array(p,float); p/=p.sum(); g=find(n/c*np.cumsum(p[::-1])[::-1],None,1e-12,1.5); C,s=composition(g); print('populations per micrometer',np.round(n*p,3)); print('   speeds (mm/s)',np.round(g.v*c*hm/2,3),' without interaction',np.round(2*np.pi*hm*n*p/2,3)); print('   share of the energy (percent)',np.round(100*s,3),'sum',round(s.sum(),12)); print('   share of the area (percent)',np.round(100*g.Z[0]**2/(g.Z[0]@g.Z[0]),2)); print('   edges',g.Q.round(2))
    print('3 populations 5:3:2'); 
    for gam in (.2,1.,5.,50.):
        p=np.array((.5,.3,.2)); g=find(np.cumsum(p[::-1])[::-1]/gam,None,1e-12,1.5); C,s=composition(g); print(' gamma=%g'%gam,'v/2pi n',np.round(g.v*gam/2/np.pi,4),'shares',np.round(s,4)); print(np.round(C.T,3))
