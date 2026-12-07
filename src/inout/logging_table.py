
# Evtl pandas nutzen!

class LoggingTable():
    
    def __init__(self,filename,columns,headers=[]):
        self.f=open(filename,"w")
        self.f.write('# '+str(columns)+'\n')
        self.ncol=len(columns)
        
    def write(self,data):
        self.f.write(str(data)+'\n')