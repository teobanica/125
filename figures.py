"""Coordinates of the points in the pictures."""
import numpy as np
from nested import find
from bosons import at,room
from ytterbium import composition
P=lambda L:' '.join('(%.3f,%.4f)'%tuple(x) for x in L)
p=np.arange(6,0,-1)/21; M=np.cumsum(p[::-1])[::-1]; r=[]; Q=None
for t in np.linspace(-1,3,57):
    g=find(M/10**t,Q,1e-12,1.3); Q=g.Q; r.append([t]+list(g.v*10**t/2/np.pi))
r=np.array(r)
for j in range(6): print('six%d'%(j+1),P(r[:,[0,j+1]]))
for gam in (1.,10.):
    r=[]; Q=None
    for f in np.append(np.linspace(.004,.48,40),[.49,.4965]):
        g=find((1/gam,f/gam),Q,1e-12,1.5); Q=g.Q; r.append([f]+list(g.v*gam/2/np.pi))
    r=np.array(r); b=at('n',1/gam,2)['v']*gam/2/np.pi
    for j in (0,1): print('two%d_%d'%(gam,j),P(r[:,[0,j+1]]),'equal populations' if j==0 else '',b if j==0 else '')
for K in (2,3,6):
    print('room%d'%K,P([(t,(at('P',at('n',10**-t,0)['P'],K)['l']-10**t)/room(K)) for t in np.linspace(-1,2.5,45)]))
g=2.; print('dots',P([(K,at('n',1/g,K)['v']*g/2/np.pi) for K in range(1,11)]),'bosons',at('n',1/g,0)['v']*g/2/np.pi)
print('curve',P([(K,at('l',g-room(K),0)['v']*g/(g-room(K))*g/2/np.pi) for K in np.linspace(1.75,10.3,60)]))
g=find((1.,.5,.2))
for j in range(3):
    x=np.linspace(-g.Q[j],g.Q[j],41); print('level%d'%(j+1),P(zip(x,(1.*(j==0)+g.T(x,np.full(41,j))@g.xi[0])/2/np.pi)))
