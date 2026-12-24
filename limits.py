"""Limits of the gas with different populations. Units hbar=2m=1, c=1.
(1) equal populations: the speed of the spin sound from the tails, and the law v_c^2-v_s^2=(K/pi) d(n v_s)/dn;
(2) almost equal populations, 2 states: the edge Q_2 is close to (log A(n)-log(p_1-p_2))/b, with b=2pi/K and A the integral of exp(b x) xi;
(3) weak repulsion, that is n large: the speeds minus 2 pi p_j, the values of xi_j at the edges, and the shares."""
import numpy as np
from bosons import kernel
from nested import find
from ytterbium import composition
def balanced(Q,K,N=80):
    x,w=np.polynomial.legendre.leggauss(N); x=x*Q; w=w*Q; A=np.eye(N)-kernel(x[:,None]-x,K)*w; f=np.linalg.solve(A,np.ones(N)); h=np.linalg.solve(A,2*x); k=kernel(Q-x,K)*w; b=2*np.pi/K
    return w@f/2/np.pi,(2*Q+k@h)/(1+k@f),(w*np.exp(b*x))@h/((w*np.exp(b*x))@f)     # density, v_c, v_s
if __name__=='__main__':
    for K in (2,3,6):
        for Q in (.3,1.,3.):
            n,vc,vs=balanced(Q,K); e=1e-3; q=[balanced(Q+j*e,K) for j in (-2,-1,1,2)]; d=lambda f:(f[0]-8*f[1]+8*f[2]-f[3])/12/e
            r=d([a[0]*a[2] for a in q])/d([a[0] for a in q])*K/np.pi; print('K=%d Q=%g n=%.4f v_c=%.6f v_s=%.6f: v_c^2-v_s^2=%.8f, right hand side %.8f'%(K,Q,n,vc,vs,vc**2-vs**2,r))
    from scipy.optimize import brentq
    q=brentq(lambda q:balanced(q,2)[0]-1,.5,6); vc,vs=balanced(q,2)[1:]; b=np.pi; print('2 states, n=1: v_c=%.5f v_s=%.5f; limits of the derivatives of Q_2: %.4f and %.4f'%(vc,vs,-1/b,(2+b*vs)/2/b))
    for f in (1e-1,1e-2,1e-3,1e-4,1e-5):
        E=lambda n,d:find((n,(n-d)/2),None,1e-14,1.5); g=E(1.,f); a=(E(1.,f*1.02).Q[1]-E(1.,f/1.02).Q[1])/2/np.log(1.02); c=(E(1.01,f).Q[1]-E(.99,f).Q[1])/.02
        print('  p_1-p_2=%g: Q_2=%.3f, derivative with respect to log(p_1-p_2) %.4f, with respect to n %.4f, speeds %.5f %.5f'%(f,g.Q[1],a,c,*g.v))
    p=np.array((.5,.3,.2))
    for n in (5,10,20,40): g=find(n*np.cumsum(p[::-1])[::-1]); print('gamma=%g: (v_j-2 pi p_j)/c^2 times p=n p_j:'%(1/n),((g.v-2*np.pi*n*p)*n).round(4),'xi_j(Q_j)',g.Z[0].round(4),'shares',composition(g)[1].round(4))
