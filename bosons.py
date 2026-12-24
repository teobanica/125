"""Equal populations: the gas with K spin states against the gas of Lieb and Liniger. Units hbar=2m=1, c=1. K=0 stands for the bosons (K=infinity)."""
import numpy as np
from scipy.special import digamma
from scipy.optimize import brentq
def kernel(x,K):
    if K==0: return 1/np.pi/(1+x*x)
    return (digamma(1+1j*x/K)-digamma((1+1j*x)/K)).real/K/np.pi if K>1 else 0*x
Zk=lambda K:-(digamma(1./K)+np.euler_gamma)/K if K else 1.
room=lambda K:2*(1-Zk(K))
def gas(Q,K,N=None):
    N=N or int(50+14*Q); x,w=np.polynomial.legendre.leggauss(N); x=x*Q; w=w*Q
    A=np.linalg.inv(np.eye(N)-kernel(x[:,None]-x,K)*w); M=kernel(Q-x,K)*w; f=A@np.ones(N); Z=1+M@f; h=A@(x*x); H=Q*Q+M@h; mu=H/Z; e=h-mu*f; et=A@(2*x); v=(2*Q+M@et)/Z
    n=w@f/2/np.pi; P=-w@e/2/np.pi; return dict(n=n,P=P,mu=mu,v=v,E=mu*n-P,Q=Q,l=1/n)
def at(key,val,K):
    return gas(np.exp(brentq(lambda t:np.log(gas(np.exp(t),K)[key]/val),np.log(1e-3),np.log(60),xtol=1e-14)),K)
if __name__=='__main__':
    print('length r_K (c=1):',{K:float(round(room(K),6)) for K in (1,2,3,4,5,6,10,20)},' K^2 r_K -> pi^2/3=%.5f:'%(np.pi**2/3),[float(round(K*K*room(K),4)) for K in (2,3,6,10,20,100)])
    print('same pressure: (length per atom - the one of the bosons)/r_K')
    for g in (.3,1.,3.,10.,50.):
        B=at('n',1/g,0); P=B['P']; r=[]; s=[]
        for K in (1,2,3,4,6,10,20): x=at('P',P,K); r.append((x['l']-B['l'])/room(K)); s.append(x['n']*x['v']/B['n']/B['v']-1)
        print('  gamma of the bosons %5.1f:'%g,np.round(r,5),' n v against the bosons, difference',np.array2string(np.array(s),precision=1))
    print('bounds: e_B(l) < e_K(l) < e_B(l-r_K), position of e_K between the bounds, 0..1')
    for g in (.7,1.,3.,10.,50.):
        r=[]
        for K in (1,2,3,6,10):
            if g>room(K): x=at('n',1/g,K); lo=at('n',1/g,0); up=at('l',g-room(K),0); r.append((x['E']/x['n']-lo['E']/lo['n'])/(up['E']/up['n']-lo['E']/lo['n']))
            else: r.append(np.nan)
        print('  gamma %5.1f:'%g,np.round(r,4))
    print('speed of the density sound: v_K/v_B, and the prediction from the room')
    for g in (.3,1.,3.,10.):
        B=at('n',1/g,0); r=[]
        for K in (1,2,3,4,6,10):
            v=at('n',1/g,K)['v']/B['v']; l=g-room(K); r.append((float(round(v,5)),float(round(at('l',l,0)['v']*g/l/B['v'],5)) if l>.02 else None))
        print('  gamma %5.1f:'%g,r)
