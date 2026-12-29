"""Real 20-byte keys. Last two bytes before the label payload carry the 6-bit index and 10 bits of the exception. Its vacant label stores the last two bits."""
from guard32 import *
def e4(x):
    return x.to(torch.float8_e4m3fn).view(torch.uint8)
def labelbytes(x):
    c,d,e,f=x.byte().unflatten(-1,(16,4)).unbind(-1)
    return c|(d<<2)|(e<<4)|(f<<6)
def flat16(v):
    return torch.cat((v.byte(),(v>>8).byte()),-1)
def encode(P,b,q,cs,mode,first):
    if mode=='sinkK':
        y=(P-b).unflatten(2,(-1,64)).transpose(-1,-2).unflatten(-1,(2,32))
        l,h=y.aminmax(dim=-1)
        l,h=cast(l),cast(h)
        c,_=project(y,l.unsqueeze(-1),h.unsqueeze(-1))
        buf=torch.cat((e4(torch.stack((l,h),-1).flatten(-2)),labelbytes(c.flatten(-2))),-1)
    else:
        use,f,x,(l,h,c,a,z,d,idx,pivot)=decision(P,b,q,cs,mode)
        h0=torch.where(a==z,127,e4(z))
        u=(pivot.bfloat16().contiguous().view(torch.int16).int()>>4)&4095
        word=idx|((u>>2)<<6)
        d=d.scatter(-1,idx,(u&3).float())
        dual=e4(torch.stack((l,h),-1).flatten(-2))
        exc=torch.cat((h0,e4(a),flat16(word)),-1)
        buf=torch.cat((torch.where(use,exc,dual),labelbytes(torch.where(use,d,c))),-1)
    if first:
        y=(P[:,:,1:64]-b).transpose(2,3)
        l,h=y.aminmax(dim=-1,keepdim=True)
        l,h=cast(l),cast(h)
        codes,_=project(y,l,h)
        word=P[:,:,:1].transpose(2,3).bfloat16().contiguous().view(torch.int16).int()
        buf[:,:,0]=torch.cat((e4(l),e4(h),flat16(word),labelbytes(F.pad(codes,(1,0)))),-1)
    assert buf.numel()*8==5*P.numel()//2 and buf.dtype==torch.uint8
    return buf.contiguous()
def decode(buf,b,first):
    raw=buf[...,:4].contiguous().view(torch.float8_e4m3fn).float()
    L,H,l,h=raw.split(1,-1)
    mode=(L>H)|L.isnan()
    word=buf[...,2:3].int()+256*buf[...,3:4].int()
    idx=word&63
    pos=torch.arange(64,device=b.device)
    spot=(pos==idx)&mode
    low=torch.where(mode,H,torch.where(pos<32,L,l))
    high=torch.where(mode,torch.where(L.isnan(),H,L),torch.where(pos<32,H,h))
    c=buf[...,4:]
    t=torch.stack([(c>>(2*i))&3 for i in range(4)],-1).flatten(-2).float()
    special=((word>>6)*64+t.int()*16).short().view(torch.bfloat16)
    if first:
        spot[:,:,0]=pos==0
        low[:,:,0]=L[:,:,0]
        high[:,:,0]=H[:,:,0]
        special[:,:,0]=word[:,:,0].short().view(torch.bfloat16).expand_as(special[:,:,0])
    return reassemble(torch.where(spot,special.float(),low+t*((high-low)/3)+b.unsqueeze(-1)))
def check():
    torch.manual_seed(3218)
    b=torch.randn(1,3,1,128)*3.
    b[...,0]=414.
    P=(b+torch.randn(2,3,256,128)*2.).bfloat16().float()
    P[...,::19]=0
    P[:,:,112,::19]=403
    q=torch.randn(2,3,2,256,128)
    cs=(torch.ones(1,256,128),torch.zeros(1,256,128))
    for mode in ['MSE','Odds','Rank','GainRank','sinkK']:
        d=encode(P,b,q,cs,mode,True)
        z=decode(d,b,True)
        if mode=='sinkK':
            target=(quant(P-b,'end')+b).bfloat16()
            target[:,:,:64]=anchor(P,b)
        else:target=writer(P,b,q,cs,mode)
        assert torch.equal(target,z),(mode,(target!=z).sum())
        print(mode,d.shape,d.numel())
if __name__=='__main__':check()
