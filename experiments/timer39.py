import sys,os,subprocess
for code,bs in [('time39','1'),('bench39','1'),('bench39','4')]:
    print('starting',code,bs,flush=True)
    subprocess.run([sys.executable,'-u',code+'.py',sys.argv[1]],check=True,env=dict(os.environ,BS=bs))
print('FINISHED')
