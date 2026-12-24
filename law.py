"""The law for unequal populations. In the space of the populations we compute mu(M) by solving the equations and D(M), and then:
(1) the squares of the speeds are the eigenvalues of D times the Hessian of the energy, both computed at fixed populations by finite differences;
(2) the forms theta_j=(sum_b w_bj dmu_b)/v_j are closed, w_j the eigenvector with first entry 1. The coordinates are the populations. The matrix D comes from the
dressed charges, so this is a test of the law and not a computation of the sounds from the energy alone, which is in rebuild.py;
(3) for the mixture of 2 condensates with constant couplings the forms are not closed."""
import numpy as np
from nested import find
def data(M,Q0): g=find(M,Q0,1e-13,1.7); return g
def frame(M,h,Q0):
    K=len(M); H=np.zeros((K,K)); c=[]
    for b in range(K):
        e=np.eye(K)[b]*h; m=[data(M+s*e,Q0).mu for s in (-2,-1,1,2)]; H[b]=(m[0]-8*m[1]+8*m[2]-m[3])/12/h
    g=data(M,Q0); return g,(H+H.T)/2,abs(H-H.T).max()
def theta(M,h,Q0):
    g,H,_=frame(M,h,Q0); v2,W=np.linalg.eig(g.D@H); o=np.argsort(-v2.real); v=np.sqrt(v2.real[o]); W=W.real[:,o]/W.real[0,o]
    return v,(W.T@H)/v[:,None],W        # theta[j,b]= coefficient of dM_b
if __name__=='__main__':
    for p in ((.6,.4),(.35,.05),(2.,.7),(.5,.3,.2),(.3,.25,.2,.1)):
        M=np.cumsum(p[::-1])[::-1]; g=data(M,None); h=.004*min(p); v,t,W=theta(M,h,g.Q); K=len(p); print(p,'speeds from D and the Hessian - from the edges:',abs(v-g.v).max())
        for f in (.04,.02):
            k=f*min(p); d=[]                                                             # d[a][j,b]= d theta_jb/dM_a, for the forms with v, and as a control with v^2
            for a in range(K):
                x=[theta(M+s*k*np.eye(K)[a],h,g.Q) for s in (-2,-1,1,2)]; y=[np.array([z[1]*z[0][:,None]**e for z in x]) for e in (0,-1)]; d.append([(q[0]-8*q[1]+8*q[2]-q[3])/12/k for q in y])
            c=[max(abs(d[a][e][j,b]-d[b][e][j,a]) for a in range(K) for b in range(a) for j in range(K))/max(abs(d[a][e]).max() for a in range(K)) for e in (0,1)]
            print('   step %.2f: curl of the forms, relative to the derivatives %.1e, control with v^2 instead of v %.1e'%(f,*c))
    G=np.array([[1.,.4],[.4,1.]])                                                      # couplings g_1=g_2=1, g_12=0.4, mass 1
    def forms(p):
        s2,W=np.linalg.eig(np.diag(p)@G); s2,W=s2.real,W.real; o=np.argsort(-s2); W=W[:,o]/W[:,o].sum(0); return (G@W)/np.sqrt(s2[o])
    k=1e-3; d=lambda a,b:sum(q*forms(np.array((1.,.7))+j*k*np.eye(2)[a])[b] for j,q in ((-2,1),(-1,-8),(1,8),(2,-1)))/12/k
    x,y=d(1,0),d(0,1); print('mixture of 2 condensates at (1,0.7): mixed derivatives of the 2 forms',x,y,'relative differences',abs(x-y)/np.maximum(abs(x),abs(y)))
