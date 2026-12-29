import sys,os,subprocess
for code,bs in [('write39','1'),('decode39','1'),('decode39','4')]:
    print('starting',code,bs,flush=True)
    subprocess.run([sys.executable,'-u',code+'.py',sys.argv[1]],check=True,env=dict(os.environ,BS=bs))
print('FINISHED')
