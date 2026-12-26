"""Avoid embedding private absolute source names in distributed LLVM objects."""
from pathlib import Path
import os,subprocess,sys
args=sys.argv[1:]
if '-c' in args:
    i=args.index('-c')+1
    if Path(args[i]).is_absolute():args[i]=os.path.relpath(args[i],Path.cwd())
sys.exit(subprocess.call(args))
