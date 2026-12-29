"""Untruncated labels on held-out exam text with BOS inserted before the first word."""
from control49 import *
from held38 import held
import time
@torch.inference_mode()
def rolling(tag,path):
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    dataset=held(m,tag,'text')
    seq=torch.cat([u for u,_ in dataset])
    assert seq.shape==(128,512)
    ids=[seq,F.pad(seq[:,:-1],(1,0),value=m.cfg.bos_token_id)]
    assert torch.equal(seq[:,:511],ids[1][:,1:])
    targets=seq[:,65:]
    E=m.param(m.root+'embed_tokens.weight')
    pos,cs=m.position(torch.zeros((1,512,1),device='cuda',dtype=torch.bfloat16))
    sub=tuple(t[:,:448] for t in cs)
    mask=k.mask8(512,'cuda')
    for _ in range(650):
        if (root49/f'{tag}_layout49.csv').is_file():break
        time.sleep(2)
    plans=layouts(tag)
    fixed=torch.full((8,128),2,dtype=torch.int32,device='cuda')
    states={}
    for b in (0,1):
        X0=E[ids[b]].bfloat16().cpu()
        for keep in (1,4):
            for rule in ('First','Flat','Mass','Raw'):states[b,keep,rule]=X0.clone()
    del E,X0
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=l.self_attn;orig=att.forward
        def forward(hidden_states,position_embeddings,**kw):
            q,K,V,_=components(att,hidden_states,position_embeddings)
            P=prekeys(att,hidden_states)[:,:,:448];bias=A.shift0(P,att)
            y=A.reconstruct(P,bias,plan)
            if keep==4:y[:,:,1:4]=P[:,:,1:4].bfloat16()
            pk=rotate(y,sub).bfloat16()
            pv=packed_value(V[:,:,:448],H)
            out=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),torch.cat((pk,K.bfloat16()),2),torch.cat((pv,V.bfloat16()),2),attn_mask=mask,enable_gqa=True)
            return att.o_proj(out.transpose(1,2).flatten(2)),None
        att.forward=forward
        for (b,keep,rule),state in states.items():
            plan=fixed if rule=='First' else plans[b,keep,rule][i]
            for x in state.split(8):
                x.copy_(l(x.cuda(),position_ids=pos,position_embeddings=cs))
        att.forward=orig
        del l,att,orig
        if i%2==0:g.log('rolling',tag,i,torch.cuda.max_memory_allocated()/2**20)
    head=m.head();norm=k.weights(m)
    rows=[]
    for j,t in enumerate(targets):
        uid=hashlib.sha256(t.numpy().tobytes()).hexdigest()
        for (b,keep,rule),state in states.items():
            losses=[];hits=0
            for start in (0,256):
                stop=min(start+256,447)
                y=t[start:stop].cuda()
                logits=k.final_logits(state[j,64+b+start:64+b+stop].cuda(),m,norm,head)
                losses.append(F.cross_entropy(logits,y,reduction='sum').item())
                hits+=int((logits.argmax(-1)==y).sum())
                del logits
            rows.append(dict(item=j+96,sha=uid,bos=b,keep=keep,method=rule,loss=sum(losses)/447,hits=hits))
    dest=root49/f'{tag}_rolling49.csv'
    save(dest.with_suffix('.part'),rows);dest.with_suffix('.part').replace(dest)
    g.log('DONE',tag)
if __name__=='__main__':rolling(*sys.argv[1].split('=',1))
