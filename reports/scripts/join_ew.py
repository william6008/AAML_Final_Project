import collections,sys
B='/home/shinmeow/workspace/course/AAML/AAML_Final_Project/reports/data/board_nodes_2026-12-11.txt'
board={}
for l in open(B):
    if l.startswith('#'): continue
    n,op,c,e,_=l.split(); board[int(n)]=(op,int(c),int(e))
ops={}
for l in open(__import__('os').path.join(__import__('os').path.dirname(__file__),'..','data','model_ops.tsv')):
    if l.startswith('#'): continue
    n,op,i,o=l.rstrip('\n').split('\t')
    def parse(s):
        r=[]
        for t in s.split()[1:]:
            p=t.split(':')
            if len(p)<3: continue
            r.append((p[0].endswith('*'),p[1],p[2]))
        return r
    ops[int(n)]=(op,parse(i),parse(o))
EW={'ADD','SUB','MUL','SQUARED_DIFFERENCE','MEAN','RSQRT'}
cls=collections.defaultdict(lambda:[0,0,0])
for n,(op,c,e) in board.items():
    if op not in EW: continue
    _,ins,outs=ops[n]
    key=(op,' '.join(('C' if k else '')+s for k,_,s in ins),outs[0][2])
    cls[key][0]+=1; cls[key][1]+=c; cls[key][2]+=e
inv=3286185007; tot=0
print(f"{'cnt':>3} {'cycles':>11} {'share':>6} {'c/el':>6}  op  inputs -> out")
for k,(cnt,c,e) in sorted(cls.items(),key=lambda kv:-kv[1][1]):
    tot+=c
    print(f"{cnt:3d} {c:11d} {100*c/inv:5.1f}% {c/e:6.1f}  {k[0]} {k[1]} -> {k[2]}")
print('elementwise total',tot,f"{100*tot/inv:.1f}%")
