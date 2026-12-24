"""Equal populations, 2 gases with K<L states at the same pressure (0 stands for bosons, that is infinitely many states). Units hbar=2m=1, c=1.
We test the inequalities 0<1/n_K-1/n_L<r_K-r_L and n_K v_K<n_L v_L, and the 2 facts behind them: for the kernels between R_K and R_L
the number W is positive, and the profile u(Q-h)/u(Q) increases with Q. We also test v_K>v_L, at the same pressure, density or edge, and the terms of order K^-4."""
import numpy as np
from scipy.integrate import quad
from bosons import kernel,room,at,gas
def odd(Q,K,L,t,h=None,N=60):
    """u=(1-R)^-1 2x on [-Q,Q] with R=(1-t)R_K+t R_L: the value at Q, and the profile at the distances h from the edge"""
    x,w=np.polynomial.legendre.leggauss(N); x=x*Q; w=w*Q; R=lambda d:(1-t)*kernel(d,K)+t*kernel(d,L)
    s=np.linalg.solve(np.eye(N)-R(x[:,None]-x)*w,2*x); f=lambda y:2*y+(R(y[:,None]-x)*w)@s; e=f(np.array([Q]))[0]; return e,(None if h is None else f(Q-h)/e)
if __name__=='__main__':
    pairs=((1,2),(1,0),(2,3),(2,6),(3,0),(6,7),(6,0)); worst=[]
    print('same pressure: (1/n_K-1/n_L)/(r_K-r_L) and n_K v_K/(n_L v_L)-1')
    for K,L in pairs:
        r=[]
        for P in (.01,.1,1.,10.,100.):
            a,b=at('P',P,K),at('P',P,L); r.append(((a['l']-b['l'])/(room(K)-(room(L) if L else 0)),a['n']*a['v']/b['n']/b['v']-1)); worst.append(r[-1])
        print('  K=%d L=%s:'%(K,L or 'bosons'),'  '.join('%.4f %.1e'%x for x in r))
    w=np.array(worst); print('all quotients between %.4f and %.4f, all differences negative:'%(w[:,0].min(),w[:,0].max()),(w[:,1]<0).all())
    lo=9;hi=-9;g=9
    for K,L in pairs:
        for t in (0.,.3,.7,1.):
            for Q in (.1,.3,1.,2.,4.):
                e=.002*Q; y=[1/odd(Q+j*e,K,L,t)[0] for j in (-2,-1,0,1,2)]; W=Q*Q*np.dot(y,(-1,16,-30,16,-1))/12/e/e/y[2]; lo=min(lo,W); hi=max(hi,W)   # W=L(1/L)'' with L=u(Q)
                h=np.linspace(.1,.9,9)*Q; g=min(g,((odd(Q+e,K,L,t,h)[1]-odd(Q-e,K,L,t,h)[1])/2/e).min()*Q)
    print('Q^2 W between %.4f and %.4f, smallest derivative of the profile times Q: %.1e'%(lo,hi,g))
    w=min(f(K)['v']/f(L)['v']-1 for K,L in pairs for f in [lambda K,P=P:at('P',P,K) for P in (.01,1.,30.)]+[lambda K,n=n:at('n',n,K) for n in (.05,.3,1.,3.)]+[lambda K,Q=Q:gas(Q,K) for Q in (.2,1.,4.)])
    print('smallest value of v_K/v_L-1, at the same pressure, density or edge: %.2e'%w)
    B=at('P',1.,0); J=B['n']*B['v']; f=lambda P:(lambda x:x['n']*x['v'])(at('P',P,0)); print('terms of order K^-4 for P=1, limits: %.4f %.4f'%(2*(B['E']/B['n']+1/J**2),2*J-(f(1.001)-f(.999))/.002))
    for K in (10,20,40):
        b=quad(lambda o:o*o*np.exp(-K*o)*(1-np.exp(-o))/(1-np.exp(-K*o)),0,60/K+5,epsabs=1e-16,limit=300)[0]; x=at('P',1.,K); print('  K=%d: %.4f %.4f'%(K,(B['l']+room(K)-x['l'])/b,(J-x['n']*x['v'])/b))
