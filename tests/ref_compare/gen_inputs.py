import random, struct, re, sys
random.seed(20261214)
s=open(sys.argv[1]).read()
def arr(name):
    m=re.search(name+r'\[5\]\[125\]\s*=\s*\{(.*?)\};',s,re.S)
    return [[int(x) for x in re.findall(r'-?\d+',b)] for b in re.findall(r'\{([^{}]*)\}',m.group(1))]
pids=arr('public_input_ids'); pmask=arr('public_attention_mask')
V=30522
recs=[]; tags=[]
def framed(body):
    L=len(body)+2; ids=[101]+body+[102]+[0]*(125-L); m=[1]*L+[0]*(125-L); return ids,m
def add(tag,ids,m): assert len(ids)==125 and len(m)==125; recs.append(ids+m); tags.append(tag)
# A: random tokens, random lengths (spec-shaped)
for i in range(120):
    L=random.randint(2,125); add('rand_L%d'%L,*framed([random.randint(1000,V-1) for _ in range(L-2)]))
# B: edge lengths
for L in (2,3,4,16,17,32,33,64,100,123,124,125):
    add('edge_L%d'%L,*framed([random.randint(1000,V-1) for _ in range(L-2)]))
# C: repeated / low-entropy tokens (row reuse, softmax ties, dedup)
for L in (5,40,125):
    for tok in (1996,1012,random.randint(1000,V-1)):
        add('same_L%d_t%d'%(L,tok),*framed([tok]*(L-2)))
    add('alt_L%d'%L,*framed([1996 if k%2 else 2003 for k in range(L-2)]))
    add('period3_L%d'%L,*framed([[2023,2003,1037][k%3] for k in range(L-2)]))
# D: extreme ids: special tokens, smallest/largest vocab ids
add('min_ids',*framed([1]*60)); add('max_ids',*framed([V-1]*60))
add('specials',*framed([random.choice([0,100,101,102,103]) for _ in range(80)]))
add('allpad_cls_sep',*framed([]))
# E: public variants: shuffled bodies, extended padding junk, length changes
for i in range(5):
    L=sum(pmask[i]); body=pids[i][1:L-1]
    b2=body[:]; random.shuffle(b2); add('pub%d_shuf'%i,*framed(b2))
    ids,m=framed(body); ids=ids[:L]+[random.randint(1000,V-1) for _ in range(125-L)]; add('pub%d_junkpad'%i,ids,m)
    add('pub%d_trunc'%i,*framed(body[:max(0,len(body)//2)]))
    add('pub%d_doubled'%i,*framed((body*3)[:123]))
# F: order / state carry-over: public samples again, interleaved and repeated
for i in (4,4,0,3,1,2,2): add('pub%d_again'%i,pids[i],pmask[i])
# G: outside the hidden-test spec (robustness of "exact for any input")
for i in range(6):
    m=[random.randint(0,1) for _ in range(125)]; add('noncontig_mask%d'%i,[random.randint(1000,V-1) for _ in range(125)],m)
add('mask_all0',[101]+[random.randint(1000,V-1) for _ in range(124)],[0]*125)
add('mask_all1_nosep',[random.randint(1000,V-1) for _ in range(125)],[1]*125)
with open('new.bin','wb') as f:
    for r in recs: f.write(struct.pack('<250i',*r))
open('new_tags.txt','w').write('\n'.join(tags)+'\n')
print(len(recs))
