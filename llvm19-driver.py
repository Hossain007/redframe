#!/usr/bin/env python3
"""Linux x86-64 build adapter for Blood 0.0.21 IR, libLLVM 19 and GCC."""
import ctypes as c
import os,sys

args=sys.argv[1:]
if args==['--version']:
    print("RedFrame LLVM 19 IR driver 1.0, GNU linker")
    sys.exit(0)
if '-c' not in args or not args[-1].endswith('.ll'):
    opts=[a for a in args if a not in ('--','-faddrsig','-Wno-override-module','-Werror=frame-larger-than','--target=x86_64-unknown-linux-gnu','-ffp-contract=off') and not a.startswith('-fuse-ld=')]
    os.execvp('gcc',['gcc',*opts])
lib=c.CDLL('libLLVM-19.so')
P,S,I=c.c_void_p,c.c_char_p,c.c_int
def call(name,result,types,*argv):
    fn=getattr(lib,'LLVM'+name)
    fn.argtypes=types
    fn.restype=result
    return fn(*argv)
for part in ['TargetInfo','Target','TargetMC','AsmPrinter','AsmParser']:
    call('InitializeX86'+part,None,[])
msg=S()
def checked(name,types,*args):
    if call(name,I,types+[P],*args,c.byref(msg)):
        raise SystemExit(msg.value.decode())
ctx=call('ContextCreate',P,[])
data=P()
checked('CreateMemoryBufferWithContentsOfFile',[S,P],os.fsencode(args[-1]),c.byref(data))
mod=P()
checked('ParseIRInContext',[P,P,P],ctx,data,c.byref(mod))
triple=b'x86_64-unknown-linux-gnu'
target=P()
checked('GetTargetFromTriple',[S,P],triple,c.byref(target))
opt=next((x[2:] for x in args if x.startswith('-O')),'0')
cpu=next((x[7:] for x in args if x.startswith('-march=')),'x86-64')
tm=call('CreateTargetMachine',P,[P,S,S,S,I,I,I],target,triple,cpu.encode(),b'',3 if opt=='3' else 2,2,0)
if not tm:raise SystemExit("No target machine")
if opt!='0':
    options=call('CreatePassBuilderOptions',P,[])
    err=call('RunPasses',P,[P,S,P,P],mod,('default<O'+opt+'>').encode(),tm,options)
    if err:raise SystemExit(call('GetErrorMessage',S,[P],err).decode())
checked('TargetMachineEmitToFile',[P,P,S,I],tm,mod,os.fsencode(args[args.index('-o')+1]),1)
