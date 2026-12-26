"""Check an installed SDK with synthetic inputs and independent C/C++ clients."""
from pathlib import Path
import argparse,json,os,shutil,struct,sys,tempfile
from build_release import ROOT,run,save,sha

def binary(folder,name):return folder/(name+'.exe' if os.name=='nt' else name)
def write(p,s):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8',newline='\n')

def qualify(prefix,compiler,work,build_dir=None,reference_probe=None):
    work.mkdir(parents=True,exist_ok=False)
    sdk=work/'SDK relocated';shutil.copytree(prefix,sdk)
    # Installed exports must be independent of the original source/build/prefix.
    for p in (sdk/'lib/cmake/MICIUS').glob('*.cmake'):
        text=p.read_text('utf-8').replace('\\','/')
        if prefix.as_posix() in text:raise RuntimeError('Non-relocatable CMake export: '+str(p))
    cxx='clang++' if compiler=='clang' else 'g++';cc='clang' if compiler=='clang' else 'gcc'
    env=dict(os.environ)
    if os.name=='nt':env['PATH']=str(sdk/'bin')+os.pathsep+env.get('PATH','')
    result={'runtime_abi':'0x00060003','compiler':compiler,'components':[],'synthetic_bridges':[]}
    for component in ('sampling','parser_llama','parser_qwen2','parser_qwen3','session','core'):
        source=work/('consumer-'+component);out=source/'build';logs=source/'logs';logs.mkdir(parents=True)
        if component.startswith('parser_'):
            fn={'parser_llama':'Llama','parser_qwen2':'Qwen2','parser_qwen3':'Qwen3'}[component]
            code=f'#include <micius_gguf.h>\nint main(void){{return Micius_{fn}ParserV1()==0;}}\n';ext='c'
        elif component=='session':
            code='#include <micius_session.h>\nint main(void){Micius_CloseChatV1(0);return Micius_ChatDirectoryV1(0)!=0;}\n';ext='c'
        elif component=='core':
            code='#include <micius_runtime.h>\n#include <micius_state.h>\n#include <cstring>\nstatic_assert(MICIUS_ABI_VERSION==0x00060003);\nint main(){MiciusConfig c{};return !(Micius_InitConfig(&c,sizeof(c)) && std::strlen(Micius_StateContractV1())==64);}\n';ext='cpp'
        else:
            code='#include <micius_sampling.h>\nint main(void){MiciusSamplingOptionsV1 s;return Micius_InitSamplingV1(&s,sizeof(s))!=1;}\n';ext='c'
        cmake=f'''cmake_minimum_required(VERSION 3.24)
project(Consumer LANGUAGES C CXX)
find_package(MICIUS 0.7.5 CONFIG REQUIRED COMPONENTS {component})
add_executable(probe main.{ext})
set_target_properties(probe PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(probe PRIVATE MICIUS::{component})
'''
        write(source/'CMakeLists.txt',cmake);write(source/('main.'+ext),code)
        run(['cmake','-S',source,'-B',out,'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
             '-DCMAKE_PREFIX_PATH='+sdk.as_posix(),'-DCMAKE_C_COMPILER='+cc,'-DCMAKE_CXX_COMPILER='+cxx],logs/'configure.log')
        run(['cmake','--build',out,'--parallel','2'],logs/'build.log')
        run([binary(out,'probe')],logs/'run.log',env=env)
        result['components'].append(component)
    # The shipped C file client exercises all parser archives and actual forward.
    out=work/'file-client';logs=work/'forward';logs.mkdir()
    run(['cmake','-S',ROOT/'examples/file-consumer','-B',out,'-G','Ninja','-DPARSERS=all',
         '-DCMAKE_PREFIX_PATH='+sdk.as_posix(),'-DCMAKE_C_COMPILER='+cc,'-DCMAKE_CXX_COMPILER='+cxx],logs/'configure.log')
    run(['cmake','--build',out,'--parallel','2'],logs/'build.log')
    sys.path.insert(0,str(ROOT/'tests'))
    from reference.qk_fixture import fixture
    seq=logs/'tokens.u32';seq.write_bytes(struct.pack('<6I',3,21,7,11,2,17))
    for name,arch,mixed in [('llama3-q4','llama',True),('qwen3-q4','qwen3',True),('qwen2-q8','qwen2',False),('smollm2-q8','llama',False)]:
        model=logs/(name+'.gguf');fixture(model,arch,mixed,False,True,context=256)
        installed=logs/(name+'-installed.f32')
        run([binary(out,'micius_model_probe'),model,work/'cache',seq,installed],logs/(name+'-installed.log'),env=env)
        item={'name':name,'installed_sha256':sha(installed)}
        for key,probe in [('source',binary(build_dir/'bin','m1_model_probe') if build_dir else None),('v074',reference_probe)]:
            if probe is None:continue
            ref=logs/(name+'-'+key+'.f32')
            run([probe,model,work/(key+'-cache'),seq,ref],logs/(name+'-'+key+'.log'),env=env)
            item[key+'_byte_equal']=ref.read_bytes()==installed.read_bytes()
            if not item[key+'_byte_equal']:raise RuntimeError('Synthetic full logits differ: '+name+' '+key)
        result['synthetic_bridges'].append(item)
    result.update(status='SDK_RELOCATION_AND_SYNTHETIC_PASS',real_model_runs=0)
    save(work/'RESULT.json',result);print('SDK QUALIFICATION PASS',work,flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix',type=Path,required=True)
    p.add_argument('--compiler',choices=('clang','gcc'),default='clang' if os.name=='nt' else 'gcc')
    p.add_argument('--build-dir',type=Path)
    p.add_argument('--reference-probe',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if not a.prefix.is_dir():p.error('SDK prefix does not exist')
    output=a.output.resolve() if a.output else Path(tempfile.mkdtemp(prefix='micius-sdk-'))/'check'
    qualify(a.prefix.resolve(),a.compiler,output,a.build_dir.resolve() if a.build_dir else None,a.reference_probe.resolve() if a.reference_probe else None)
if __name__=='__main__':main()
