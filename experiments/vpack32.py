"""Bitplane value packing. Per 64x128 page, 16 route bytes, 2032 label bytes, 512 endpoint bytes."""
from pack32 import *
import trade32
def vpack(P,q,cs,v,H,rule):
    target,flags,(l,h,c)=trade32.routes(P,q,cs,v.float()@H,rule)
    B,A,n,_=v.shape
    tag=flags.view(B,A,-1,64)
    bits=1<<tag
    plane=torch.arange(4,device=P.device)
    off=bits.cumsum(-1)-bits+1
    address=(off[...,None]+plane).masked_fill(plane>=bits[...,None],0)
    x=c.byte().view(B,A,-1,64,1,16,8)
    parts=(((x>>plane[:,None,None])&1)<<torch.arange(8,device=P.device)).sum(-1).byte()
    packet=torch.empty((B,A,n//64,128,16),device=P.device,dtype=torch.uint8)
    packet.scatter_(-2,address.flatten(-2)[...,None].expand(-1,-1,-1,-1,16),parts.flatten(-3,-2))
    packet[:,:,:,0]=labelbytes(tag)
    fields=e4(torch.cat((l,h),-1))
    assert packet.numel()+fields.numel()==P.numel()*5//16
    return packet,fields,target
def vread(packet,fields):
    z=packet[...,0,:]
    tag=torch.stack([(z.int()>>(2*j))&3 for j in range(4)],-1).flatten(-2)
    bits=1<<tag
    base=bits.cumsum(-1)-bits+1
    labels=0
    for j in range(4):
        pos=(base+j).masked_fill(bits<=j,0)
        part=packet.gather(-2,pos[...,None].expand(-1,-1,-1,-1,16))
        labels=labels+((((part[...,None].int()>>torch.arange(8,device=part.device))&1).flatten(-2))<<j).masked_fill((bits<=j)[...,None],0)
    l,h=fields.view(torch.float8_e4m3fn).float().split(1,-1)
    return (l+labels.view_as(l.expand(*l.shape[:-1],32))*((h-l)/((1<<bits)-1).flatten(-2)[...,None,None])).flatten(-2)
if __name__=='__main__':
    torch.manual_seed(32)
    v=torch.randn(2,3,256,128)
    cs=(torch.ones(1,256,128),torch.zeros(1,256,128))
    q=torch.randn(2,3,4,256,128)
    a,b,c=vpack(v,q,cs,v,torch.eye(128),'Joint')
    assert torch.equal(c,vread(a,b))
    print('Verified bit planes',a.numel()+b.numel())
