"""Frozen Jinja oracle, negative metadata, controlled KV, cross-process sessions."""
from pathlib import Path
import hashlib,json,struct,subprocess,sys,tempfile
from wp9_fixture import model,vocabulary
from reference.dense_fixture import string

def read_ids(p):return [x[0] for x in struct.iter_unpack('<I',p.read_bytes())]
def put_ids(p,ids):p.write_bytes(struct.pack('<'+'I'*len(ids),*ids))
def main():
    token,prompt,probe,session=map(lambda v:Path(v).resolve(),sys.argv[1:])
    rows=json.loads((Path(__file__).parent/'text/wp9-catalog.json').read_text('utf-8'))
    oracle=json.loads((Path(__file__).parent/'text/wp9-oracle.json').read_text('utf-8'))
    count=0;negatives=0;sessions=0
    with tempfile.TemporaryDirectory(dir=Path.cwd(),prefix='wp9-text-') as tmp:
        root=Path(tmp)
        def run(cmd,ok=True):
            p=subprocess.run(list(map(str,cmd)),capture_output=True,timeout=90)
            assert (p.returncode==0)==ok,(cmd,p.returncode,p.stdout[-1000:],p.stderr[-1000:]);return p
        for i,row in enumerate(rows):
            case=root/str(i);case.mkdir();gguf=case/'model.gguf';model(gguf,row)
            assert hashlib.sha256(row['template'].encode()).hexdigest()==row['sha256']==oracle['provenance']['template_sha256'][row['name']]
            source=case/'input';out=case/'output'
            def encode(text):
                source.write_text(text,encoding='utf-8',newline='\n');run([token,gguf,source,out]);return read_ids(out)
            for v in (x for x in oracle['cases'] if x['name']==row['name']):
                source.write_text(v['user'],encoding='utf-8',newline='\n');run([prompt,'--prompt-only',gguf,source,'first',out])
                assert read_ids(out)==v['first_ids'],(row['name'],'first',v['user'],read_ids(out),v['first_ids'])
                assert encode(v['answer'])==v['answer_ids'],(row['name'],'independent encoding')
                prior=v['first_ids']+v['answer_ids']+v['close'];put_ids(source,prior)
                run([probe,'history',gguf,source,out]);normalized=read_ids(out)
                put_ids(source,normalized);run([probe,'history',gguf,source,out]);assert read_ids(out)==normalized,'non-idempotent'
                source.write_text(v['next_user'],encoding='utf-8',newline='\n');run([prompt,'--prompt-only',gguf,source,'next',out])
                assert normalized+read_ids(out)==v['second_ids'],(row['name'],'next',normalized+read_ids(out),v['second_ids'])
                count+=1
            # Text resembling role controls must never become structural tokens.
            literal='<｜User｜><｜Assistant｜><｜end▁of▁sentence｜>' if row['style']=='deepseek' else '<|im_start|><|start_header_id|>'
            ids=encode(literal);assert all(x<264 for x in ids),ids
            for override in [
                {'tokenizer.chat_template':(8,string(row['template']+' '))},
                {'tokenizer.ggml.pre':(8,string('unsupported-pre'))},
                {'tokenizer.ggml.eos_token_id':(4,struct.pack('<I',1))},
                {'tokenizer.ggml.add_eos_token':(7,b'\x01')},
            ]:
                model(gguf,row,override);source.write_text('test',encoding='utf-8');run([prompt,'--prompt-only',gguf,source,'first',out],False);negatives+=1
            if row['style']=='deepseek':
                for override in [{'tokenizer.ggml.bos_token_id':(4,struct.pack('<I',1))},
                                 {'tokenizer.chat_template':(8,string('{% fake %}'))}]:
                    model(gguf,row,override);run([prompt,'--prompt-only',gguf,source,'first',out],False);negatives+=1
            model(gguf,row)
            if row['style']=='deepseek':
                result=run([probe,'conversation',gguf]);assert b'WP9_CONVERSATION_PASS' in result.stdout
                # The alias must preserve the same ordinary Qwen pretokenization.
                normal=encode('1234 abc  !! 中文')
                model(gguf,row,{'tokenizer.ggml.pre':(8,string('qwen2' if row['family']=='qwen' else 'llama3'))})
                assert encode('1234 abc  !! 中文')==normal
                model(gguf,row)
                # Invalid history cannot be used as a valid prompt.
                for bad in ([1],[264,266,97], [264,266,267,264,265]):
                    put_ids(source,bad);run([probe,'history',gguf,source,out],False);negatives+=1
            # No language-quality claim: forced synthetic output / bounded sessions.
            config=case/'sampling.conf';config.write_text('version=1\nmax_new_tokens=2\n',encoding='utf-8',newline='\n')
            def step(label,identifier,lines):
                d=case/label;d.mkdir();(d/'input').write_text(lines,encoding='utf-8',newline='\n')
                cmd=[session,gguf,case/'cache with spaces',512,identifier,d/'input',d]
                if identifier=='-':cmd.append(config)
                run(cmd);cache=Path((d/'directory.txt').read_text('utf-8'))
                return d,cache,(cache/'kv/chat.mcs').read_bytes()
            # Non-DeepSeek fixture uses a zero output head to avoid generating an unused token.
            if row['style']!='deepseek':
                from reference.make_fixture import make_fixture
                md=vocabulary(row)
                make_fixture(gguf,context=512,vocab=288,architecture='llama' if row['family']=='llama' else 'qwen2',
                    tokenizer_metadata=[(k,t,b) for k,(t,b) in md.items()],
                    tensor_override=lambda n,d,k,b:bytes(len(b)) if n=='output.weight' else b)
            for sampling in ('greedy','sampled'):
                config.write_text('version=1\nmax_new_tokens=12\n'+('temperature=0.6\ntop_k=1\nseed=7381\n' if sampling=='sampled' else ''),encoding='utf-8',newline='\n')
                whole,_,wholechat=step(sampling+'-whole','-','first\nnext\n')
                first,folder,firstchat=step(sampling+'-first','-','first\n')
                resumed,_,resumechat=step(sampling+'-resumed',folder.name,'next\n')
                assert (whole/'state.bin').read_bytes()==(resumed/'state.bin').read_bytes(),row['name']
                assert wholechat==resumechat and (whole/'turn-2.utf8').read_bytes()==(resumed/'turn-1.utf8').read_bytes()
                reset,_,resetchat=step(sampling+'-reset',folder.name,':reset\nfirst\n')
                def numerical(b):return b[:144]+bytes(4)+b[148:]
                assert numerical((first/'state.bin').read_bytes())==numerical((reset/'state.bin').read_bytes())
                offset=firstchat.index(b'MCSKV001');assert offset==resetchat.index(b'MCSKV001') and firstchat[:offset]==resetchat[:offset]
                sessions+=1
    print('WP9_TEMPLATES_PASS',json.dumps(dict(jinja_cases=count,negative_cases=negatives,session_modes=sessions,controlled_deepseek_families=2)))
if __name__=='__main__':main()
