"""Additional decoder classes using checkpoint-local parameters and standard rotary attention."""
import fit21 as g
from gap_fit import Model, AutoConfig,Tokenizer,Path,json,torch,log,math
from large_models import rotate
class Standard(Model):
    def __init__(self,path):
        c=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        if c.model_type not in ('llama','qwen3'):
            super().__init__(path)
            return
        if c.model_type=='llama':
            from transformers.models.llama.modeling_llama import LlamaDecoderLayer as Layer,LlamaRotaryEmbedding as Rot
        else:
            from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer as Layer,Qwen3RotaryEmbedding as Rot
        self.path=Path(path)
        self.cfg=c;self.hybrid=False;self.root='model.'
        self.cfg._attn_implementation='sdpa'
        self.d=getattr(c,'head_dim',None) or c.hidden_size//c.num_attention_heads
        self.h=c.num_key_value_heads;self.g=c.num_attention_heads//self.h
        self.depth=int(math.log2(self.d))
        self.Layer=Layer;self.rope=Rot(c).cuda()
        self.idx=json.loads((self.path/'model.safetensors.index.json').read_text())['weight_map']
        self.cache={}
        self.tok=Tokenizer.from_file(str(self.path/'tokenizer.json'))
        log(c.model_type,c.num_hidden_layers,self.h,self.g,self.d,getattr(c,'sliding_window',None))
def components(mod,x,cs):
    if not hasattr(mod,'q_norm') or mod.q_proj.out_features==mod.config.num_attention_heads*mod.head_dim*2:
        return original(mod,x,cs)
    d=mod.head_dim
    shape=(len(x),x.size(1),-1,d)
    q=mod.q_norm(mod.q_proj(x).view(shape))
    k=mod.k_norm(mod.k_proj(x).view(shape))
    v=mod.v_proj(x).view(shape)
    q=rotate(q.transpose(1,2),cs).float()
    k=rotate(k.transpose(1,2),cs).float()
    return q.reshape(len(x),k.size(1),-1,x.size(1),d),k,v.transpose(1,2).float(),None
original=g.components
g.Model=Standard
g.components=components
if __name__=='__main__':
    g.settings()
    g.calibrate(*g.sys.argv[1].split('=',1))
