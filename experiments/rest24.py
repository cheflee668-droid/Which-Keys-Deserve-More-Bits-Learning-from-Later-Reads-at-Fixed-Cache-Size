import extend21 as x
import os,sys
os.environ['STREAMS']='48'
x.a.run(*sys.argv[1].split('=',1),'stream','bfrest24',['ref'])
