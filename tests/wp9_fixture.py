"""Small deterministic byte-BPE vocabulary and controlled synthetic forward."""
import struct
from chat_text_tests import alphabet
from dense_text_tests import metadata as legacy_metadata
from reference.dense_fixture import string
from reference.make_fixture import make_fixture

def vocabulary(row):
    if row['style']!='deepseek':
        values=legacy_metadata('llama-bpe' if row['family']=='llama' else 'qwen2',row['template'])
        return values
    words=alphabet()+['ab','bc','abc','aa','aaaa',alphabet()[32]+'1','12','!!']
    words+=['<｜begin▁of▁sentence｜>','<｜end▁of▁sentence｜>','<｜User｜>','<｜Assistant｜>','<think>','</think>']
    kinds=[1]*264+[3]*4+[4]*2
    while len(words)<288:words.append('unused'+str(len(words)));kinds.append(5)
    def array(t,x):return struct.pack('<IQ',t,len(x))+b''.join(x)
    return {'tokenizer.ggml.model':(8,string('gpt2')),
      'tokenizer.ggml.pre':(8,string('llama-bpe' if row['family']=='llama' else 'deepseek-r1-qwen')),
      'tokenizer.ggml.tokens':(9,array(8,list(map(string,words)))),
      'tokenizer.ggml.token_type':(9,array(5,[struct.pack('<i',i) for i in kinds])),
      'tokenizer.ggml.merges':(9,array(8,list(map(string,['a b','b c','ab c','a a','aa aa',alphabet()[32]+' 1','1 2','! !'])))),
      'tokenizer.ggml.eos_token_id':(4,struct.pack('<I',265)),
      'tokenizer.ggml.bos_token_id':(4,struct.pack('<I',264)),
      'tokenizer.ggml.add_bos_token':(7,b'\x01'),
      'tokenizer.chat_template':(8,string(row['template']))}

def controlled(eos):
    # One-hot residual stream, live K/V; output sequence is intentionally known.
    sequence=[10,119,104,121,269,32,79,75] # LF -> why -> </think> -> space -> OK -> EOS
    states={token:i for i,token in enumerate(sequence)}
    def tensors(name,dims,kind,raw):
        if name=='token_embd.weight':
            width,rows=dims;data=bytearray(len(raw))
            for row in range(rows):struct.pack_into('<f',data,(row*width+states.get(row,8+row%(width-8)))*4,1.)
            return data
        if kind==0 and name.endswith('.bias'):return bytes(len(raw))
        if kind!=8:return raw
        cols,rows=dims;data=bytearray((struct.pack('<e',1.)+bytes(32))*(cols//32*rows))
        def weight(row,col):data[(row*(cols//32)+col//32)*34+2+col%32]=1
        if name=='output.weight':
            for col,row in enumerate(sequence[1:]+[eos]):weight(row,col)
        elif name.endswith(('attn_k.weight','attn_v.weight')):
            for row in range(rows):weight(row,row%cols)
        return data
    return tensors

def model(path,row,override=None):
    values=vocabulary(row)
    if override:values.update(override)
    return make_fixture(path,context=512,vocab=288,architecture='llama' if row['family']=='llama' else 'qwen2',
        tokenizer_metadata=[(k,t,b) for k,(t,b) in values.items()],tensor_override=controlled(265))
