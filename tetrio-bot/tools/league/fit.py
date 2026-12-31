"""Fits BRAIN: the chance that a person takes each placement. Checks on held-out rounds, then fits on all."""
import json,sys,numpy as np,torch
from concurrent.futures import ProcessPoolExecutor
S=sys.argv[1]
def load():
    m=np.array(json.load(open(S+'/feat.json')));F=np.fromfile(S+'/feat.bin',np.float32);X=F.reshape(m[:,0].sum(),-1)
    off=np.concatenate([[0],np.cumsum(m[:,0])]);return m,X,off
def pack(m,X,off,idx,mx):
    n=X.shape[1];A=np.zeros((len(idx),mx,n),np.float32);M=np.zeros((len(idx),mx),bool)
    for j,i in enumerate(idx):A[j,:m[i,0]]=X[off[i]:off[i+1]];M[j,:m[i,0]]=1
    return torch.tensor(A),torch.tensor(M),torch.tensor(m[idx,1])
class Net(torch.nn.Module):
    def __init__(s,n,h):
        super().__init__();s.lin=torch.nn.Linear(n,1,bias=False);s.a=torch.nn.Linear(n,h) if h else None;s.b=torch.nn.Linear(h,1,bias=False) if h else None
        torch.nn.init.zeros_(s.lin.weight)
        if h:torch.nn.init.zeros_(s.b.weight)
    def forward(s,x):
        o=s.lin(x)
        if s.a:o=o+s.b(torch.tanh(s.a(x)))
        return o[...,0]
def run(net,d):
    return torch.log_softmax(net(d[0]).masked_fill(~d[1],-1e9),1)
def train(h,wd,tr,te,ep,seed=0):
    torch.manual_seed(seed);torch.set_num_threads(1);net=Net(tr[0].shape[2],h);opt=torch.optim.AdamW(net.parameters(),3e-3,weight_decay=wd);hist=[]
    for e in range(ep):
        net.train();P=torch.randperm(len(tr[2]))
        for k in range(0,len(P),64):
            i=P[k:k+64];l=-run(net,(tr[0][i],tr[1][i]))[torch.arange(len(i)),tr[2][i]].mean();opt.zero_grad();l.backward();opt.step()
        if te is not None:
            with torch.no_grad():
                q=run(net,te);t=torch.arange(len(te[2]));hist.append([-q[t,te[2]].mean().item(),(q.argmax(1)==te[2]).float().mean().item()])
    return net,hist
def job(a):
    h,wd,f=a;m,X,off=load();ok=np.flatnonzero(m[:,1]>=0);mx=m[:,0].max();r=m[ok,2]%5==f
    _,H=train(h,wd,pack(m,X,off,ok[~r],mx),pack(m,X,off,ok[r],mx),30);return a,H
if __name__ == '__main__':
    with ProcessPoolExecutor(4) as p:
        last = [H[-1] for _, H in p.map(job, [(16, .1, f) for f in range(5)])]
    print('held-out rounds: surprise %.3f, same move %.3f' % tuple(np.mean(last, 0)))
    m, X, off = load()
    ok = np.flatnonzero(m[:, 1] >= 0)
    net, _ = train(16, .1, pack(m, X, off, ok, m[:, 0].max()), None, 30)
    r = lambda t: [round(v, 3) for v in t.detach().flatten().tolist()]
    json.dump({'direct': r(net.lin.weight), 'hidden': [r(w) + r(b) for w, b in zip(net.a.weight, net.a.bias)], 'out': r(net.b.weight)},
              open(S + '/brain.json', 'w'), separators=(',', ':'))
