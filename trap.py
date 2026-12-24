"""The experiment in Florence in the local density approximation: one tube with 20 atoms of every spin state, axial frequency 80 Hz.
We compute the cloud, the speed in the center, which is the position of the maximum of the ideal line, and the speed averaged with the weight of
the density response, n/v, which is the center of the line. We also consider a tube with 10 atoms of every spin state."""
import numpy as np
from bosons import gas
from ytterbium import c,hm
from scipy.interpolate import interp1d
from scipy.optimize import brentq
w=2*np.pi*80; k=(w/hm/c**2)               # potential k^2 y^2, with y=c x, energies in hbar^2c^2/2m; hm in mm/s micrometer = 1e-9 m^2/s = 1e3 micrometer^2/s
k=k/1e3
def cloud(K,N1=20):
    T=[gas(q,K) for q in np.exp(np.linspace(np.log(2e-3),np.log(12),160))]; mu=np.array([t['mu'] for t in T]); f=lambda key:interp1d(np.append(0,mu),np.append(0,[t[key] for t in T]),kind='cubic')
    n,v,P=f('n'),f('v'),f('P'); N=(K or 1)*N1 if K else N1
    t,u=np.polynomial.legendre.leggauss(200); y=lambda m:np.sqrt(m)/k*np.sin(np.pi/2*t); dy=lambda m:np.sqrt(m)/k*np.pi/2*np.cos(np.pi/2*t)*u
    tot=lambda m:(n(m-(k*y(m))**2)*dy(m)).sum(); m=brentq(lambda m:tot(m)-N,mu[2],mu[-1]*.99); loc=m-(k*y(m))**2; n_=n(loc); v_=v(loc); return dict(n0=n(m)*c,R=np.sqrt(m)/k/c,v0=v(m)*c*hm/2,va=(n_*dy(m)).sum()/(n_/v_*dy(m)).sum()*c*hm/2,g=(n_*dy(m)).sum()/(n_**2*dy(m)).sum())
if __name__=='__main__':
    for N1 in (20,10):
        r={K:cloud(K,N1) for K in range(1,7)}; print('%d atoms per state'%N1)
        for K,x in r.items(): print('K=%d: density per state in the center %.2f per micrometer, radius %.1f micrometers, 1/mean n = gamma %.2f, speed in the center %.2f mm/s, increase %.1f percent, mean speed %.2f, increase %.1f percent'%(K,x['n0']/K,x['R'],x['g'],x['v0'],100*(x['v0']/r[1]['v0']-1),x['va'],100*(x['va']/r[1]['va']-1)))
