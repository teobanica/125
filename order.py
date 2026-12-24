"""The order of the speeds. The first sound is the fastest, by a theorem. We test this for up to 7 states, with random edges,
and we look for a wrong order of the other sounds. We also compute the derivative of eta_1/xi_1 on [0,Q_1]. Then we give an example with 3 states where the third sound is faster than the second one. Units hbar=2m=1, c=1."""
import numpy as np
from nested import Gas
if __name__=='__main__':
    rng=np.random.default_rng(3); s=first=other=0; inc=9
    for t in range(1000):
        K=int(rng.integers(2,8)); Q=np.exp(rng.uniform(np.log(.03),np.log(6),K)); Q=[Q,np.sort(Q),np.sort(Q)[::-1]][t%3]; g=Gas(Q,1.2); s+=1
        x=np.linspace(0,Q[0],41)[1:]; T=g.T(x,np.zeros(40,int)); q=(2*x+T@(g.inv@(2*g.X*(g.lev==0))))/(1+T@g.xi[0]); inc=min(inc,(np.diff(q)/np.diff(x)).min())
        first+=(g.v[1:]>=g.v[0]).any(); o=(g.v[2:]>g.v[1:-1]*(1+1e-6)).any(); other+=o
        if o: j=np.argmax(g.v[2:]/g.v[1:-1])+1; print('  edges',g.Q.round(2),'sounds %d and %d:'%(j+1,j+2),g.v[j:j+2],'populations/n',(g.p/g.M[0])[j-1:j+2])
    print('random edges tested: %d, first sound not the fastest: %d, wrong order of the other ones: %d'%(s,first,other))
    print('smallest derivative of eta_1/xi_1 on [0,Q_1]: %.4f'%inc)
    for Q in ((1.,5.,8.),(1.,3.5,8.),(1.,3.,8.)):
        for d in (1.5,2.5): g=Gas(Q,d); print('edges',Q,'gamma=%.4f'%(1/g.M[0]),'v',g.v,'(p1-p2)/n=%.2e (p2-p3)/n=%.2e'%tuple(-np.diff(g.p)/g.M[0]))
