import sys
import os
import platform

if platform.system()=='Windows':
    print("Starting Jupyter Lab on Windows platform")
    PPP_PATH=os.path.dirname(__file__)
    os.environ['PPP_PATH']=PPP_PATH
    os.system(PPP_PATH+"\\PPPenv\\Scripts\\activate & jupyter lab & deactivate")
else:
    print("Starting Jupyter Lab on Linux platform")
    PPP_PATH=os.path.dirname(__file__)
    os.environ['PPP_PATH']=PPP_PATH
    os.system(". "+PPP_PATH+"/PPPenv/bin/activate && jupyter lab && deactivate")
