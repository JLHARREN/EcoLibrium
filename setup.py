import sys
import os
import platform

if platform.system()=='Windows':
    print('Generating virtual environment on Windows')
    os.system("python -m venv PPPenv --prompt=\"PPP Environment\"")
    print("Installing dependancies")
    os.system(r"PPPenv\Scripts\activate && pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt")
    print("Done.")
else:
    print('Generating virtual environment on '+platform.system())
    os.system('python -m venv PPPenv --prompt="PPP Environment"')
    print("Installing dependancies")
    os.system(r". PPPenv/bin/activate && pip3 install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt")
    print("Done.")
