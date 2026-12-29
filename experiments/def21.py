"""Re-score the DEFECT adaptations using exactly the primary evaluation batch."""
import sys
import eval18 as e
sel=e.nativeSelect
e.nativeSelect=lambda m,ds:[(e.torch.cat((b[i][0],b[i+1][0])),b[i][1]+b[i+1][1]) for b in [sel(m,ds)] for i in range(0,len(b),2)]
if __name__=='__main__':
    e.go(*sys.argv[1].split('=',1),'text/def21_',['def64','def32','def16'])
