"""The gas with K spin states and arbitrary populations at zero temperature: the K nested integral equations.
Units hbar=2m=1 and c=1. Level 0 = rapidities of the atoms, levels 1..K-1 = spin rapidities, with edges Q[0..K-1].
Densities M[j] of the levels, so that the populations are p[j]=M[j]-M[j+1]."""
import numpy as np
a=lambda x,s:s/2/np.pi/(s*s/4+x*x)
class Gas:
    def __init__(g,Q,dens=1.):
        g.Q=Q=np.array(Q,float); K=g.K=len(Q); g.x=[];g.w=[]
        for q in Q:
            m=max(1,int(np.ceil(q/1.2*dens))); t,u=np.polynomial.legendre.leggauss(int(14*dens)+4)
            e=np.linspace(-q,q,m+1); h=(e[1:]-e[:-1])/2; g.x.append((((e[1:]+e[:-1])/2)[:,None]+h[:,None]*t).ravel()); g.w.append((h[:,None]*u).ravel())
        X=np.concatenate(g.x); W=np.concatenate(g.w); lev=np.concatenate([[j]*len(x) for j,x in enumerate(g.x)]); g.X,g.W,g.lev=X,W,lev
        def T(x,lx):
            d=x[:,None]-X; dl=np.abs(lx[:,None]-lev); r=np.where(dl==1,a(d,1.),0.)-np.where((dl==0)&(lev>0),a(d,2.),0.); return r*W
        g.T=T; g.inv=np.linalg.inv(np.eye(len(X))-T(X,lev)); g.j=np.arange(K); Te=T(Q,g.j); g.Te=Te
        def dress(f): s=g.inv@f(X,lev); return s,f(Q,g.j)+Te@s
        g.dress=dress
        c=[dress(lambda x,l,b=b:1.*(l==b)) for b in range(K)]; g.Z=np.array([y[1] for y in c]); g.xi=np.array([y[0] for y in c])  # Z[b,j]
        e=dress(lambda x,l:2*x*(l==0)); g.eta=e[1]; g.v=g.eta/g.Z[0]
        rho=g.xi[0]/2/np.pi; g.rho=rho; g.M=np.array([(W*rho)[lev==b].sum() for b in range(K)]); g.E=(W*rho*X**2)[lev==0].sum()
        s,se=dress(lambda x,l:x*x*(l==0)); g.mu=np.linalg.solve(g.Z.T,se)       # energies h[b] of the levels: eps=x^2-sum mu_b xi_b vanishes at the edges
        g.P=-(W*(s-g.mu@g.xi))[lev==0].sum()/2/np.pi; g.p=g.M-np.append(g.M[1:],0)
        g.D=g.Z@np.diag(g.v)@g.Z.T/np.pi
def find(M,Q0=None,tol=1e-12,dens=1.):
    """edges for given level densities M, by Newton: dM_b/dQ_j=Z_bj Z_0j/pi"""
    M=np.array(M,float); Q=np.array(Q0 if Q0 is not None else np.pi*np.ones(len(M))*M[0]*.6,float)
    for it in range(200):
        g=Gas(Q,dens); r=M-g.M
        if abs(r).max()<tol: return g
        d=np.linalg.solve(g.Z*g.Z[0]/np.pi,r); s=min(1,.4*min(1/np.maximum(-d/Q,1e-9))) if (d<0).any() else 1; s=min(s,1.5/abs(d).max()) if abs(d).max()>1.5 else s; Q=Q+s*d
    raise ArithmeticError('no convergence')
if __name__=='__main__':
    for p in ((.6,.4),(.5,.3,.2),(.4,.25,.15,.1,.07,.03)):
        M=np.cumsum(p[::-1])[::-1]
        for n in (.1,1.,5.):
            g=find(n*M); print(p,'n=%g'%n,'v/n',g.v/n,'2 pi p',2*np.pi*np.array(p),'E-(mu M-P)',g.E-(g.mu@g.M-g.P),'D0b-2M',abs(g.D[0]-2*g.M).max(),'Q',g.Q.round(3))
