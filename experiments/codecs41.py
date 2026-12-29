"""Run pinned upstream numerical modules under the common attention evaluator."""
import sys,os,torch,types,logging,json,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
root=Path(__file__).resolve().parent
vendor=root/'official41'
sys.path.insert(0,str(vendor))
for project in json.loads((root/'pins41.json').read_text()).values():
    for path,digest in project['files'].items():
        assert hashlib.sha256((vendor/path).read_bytes()).hexdigest()==digest
from method.ChanMix import chanmix_utils as cu
from method.ChanMix import quantize_class_v1 as cm
from mixkvq.manager import MixKVQManager
# Evaluation uses local token IDs and no Hadamard on the AATC path.
def unused(*a,**kw):raise AssertionError('Optional path was unexpectedly called')
sys.modules['loguru']=NS(logger=logging.getLogger('upstream'))
sys.modules['loguru'].logger.remove=lambda:None
sys.modules['loguru'].logger.add=lambda *args,**kw:None
sys.modules['palu.data_utils']=NS(get_calib_data=unused)
sys.modules['palu.model.modules.hadamard_utils']=NS(apply_hadamard=unused)
from palu.model.modules.svd_linear import HeadwiseLowRankModule as HL
import rd_calibration as rd,run_bit_allocation as alloc
from copy import copy
def one(cfg):
    settings=copy(cfg);settings.num_hidden_layers=1
    settings.hidden_size=128*cfg.num_attention_heads
    return settings
def chan(cfg,profile):
    config=one(cfg)
    arg=cu.ChanMixArgs('local',cache_profile_path=str(profile))
    kc,vc=cu.load_channel_bit(arg,cfg)
    assert (kc[1].sum(-1)==cfg.num_key_value_heads*256).all()
    return [kc,vc]
def cminit(cfg,plans,i,fp16=False):
    gs=64 if fp16 else 32
    dst=[]
    for j,conf in enumerate(plans):
        sc=tuple(z[i:i+1] for z in conf)
        opt=cm.KVQuantizeMethodConfig(token_group_size=[gs,1][j],channel_group_size=[1,gs][j],residual_size=1,quantize_dtype=torch.float16 if fp16 else torch.float8_e4m3fnuz,storage_config=sc)
        dst.append(cm.TokenChannelWiseQuantize({},cm.QuantizeConfig(2,torch.float16),one(cfg),opt))
    return dst
def cmround(codec,X):
    B,H,T,D=X.shape
    # One flattened batch of independent complete, aligned records. No temporal group spans records.
    y=X.transpose(1,2).contiguous().reshape(1,B*T,H*D).half()
    codec.cache_buffer[0]=cm.KVBuffer(codec.kv_quantize_config_list[0],0)
    codec.scale[0]=codec.scale[0].new_empty(0)
    codec.zero_point[0]=codec.zero_point[0].new_empty(0)
    codec.residual_buffer[0]=cm.ResidualBuffer(1,codec.token_group_size,0,torch.float16)
    codec.update_cache_triton_v1(torch.cat([y,y[:,:1]*0],1),0)
    rec=codec.get_cache_triton_v1(0)[:,:B*T].view(B,T,H,D).transpose(1,2)
    n=sum(x.nbytes for x in [codec.scale[0],codec.zero_point[0],codec.cache_buffer[0].get_buffer()])
    assert n==B*T*H*40,n
    return rec.bfloat16()
def mxinit(cfg,f=1,h=15,T=512):
    m=MixKVQManager(one(cfg),1,T,torch.float16,group_size=128,page_size=128,first_few_fp16=0,fp16_ratio=f/128,int4_ratio=h/128,int2_ratio=(128-f-h)/128)
    m.allocate_slot(9)
    return m
def mxround(m,Q,K,V,f=1):
    keys=[];values=[]
    for q,k,v in zip(Q,K,V):
        m.free_seq(9);m.allocate_slot(9)
        m.ingest_prefill(9,0,k[None].half(),v[None].half(),q.flatten(0,1)[None].half())
        st=m.state[0][0]
        total=sum(getattr(st,attr).nbytes for attr in st.__slots__ if torch.is_tensor(getattr(st,attr)))
        assert total==k.size(0)*(1024+(39920+1008*(f-1))*k.size(1)//512),(total,k.size())
        a,b=m._reconstruct(0,0,st)
        keys.append(a);values.append(b)
    return torch.cat(keys).bfloat16(),torch.cat(values).bfloat16()
def smoke():
    import pickle
    cfg=NS(num_hidden_layers=1,num_attention_heads=32,num_key_value_heads=8,hidden_size=4096)
    P=root/'measure41'/'smoke41.pkl'
    P.write_bytes(pickle.dumps([(torch.randn(1024).abs(),None)]))
    Q=torch.randn(2,8,4,512,128,device='cuda')
    K=torch.randn(2,8,512,128,device='cuda')
    for x in mxround(mxinit(cfg),Q,K,K):print('MX',x.shape,(x-K).square().mean().item())
    for m in cminit(cfg,chan(cfg,P),0):
        x=cmround(m,K)
        print('CM',x.shape,(x-K).square().mean().item())
if __name__=='__main__':smoke()
