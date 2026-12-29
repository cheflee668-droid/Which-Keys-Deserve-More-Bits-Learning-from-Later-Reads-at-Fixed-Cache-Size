"""Run on a separate staged copy of experiments/. Use one checkpoint per process."""
import os,sys,time,gc
from pathlib import Path

def suite(tag,path,steps):
    import torch
    import cal50,roll50,paired50
    root=Path("measure50")
    for task in steps:
        torch.cuda.empty_cache()
        print("BEGIN",tag,task,flush=True)
        if task=="fit":
            if not (root/f"{tag}_cost50.csv").exists():
                cal50.train(tag,path)
        elif task=="exam":
            if not (root/f"{tag}_exam50.csv").exists():
                roll50.exam(tag,path)
        else:
            mode,size={"grid":("grid",512),"codec":("codec",512),"long":("long",8064),"external":("codec",8064)}[task]
            paired50.run(tag,path,size,mode)
        gc.collect()
    print("SUITE DONE",tag,flush=True)
if __name__=="__main__":
    suite(*sys.argv[1].split("=",1),sys.argv[2:] or ["fit","grid","codec","exam","long","external"])
