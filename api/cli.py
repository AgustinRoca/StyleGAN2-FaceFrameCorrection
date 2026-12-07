import os
import sys

# Run from the api folder, wherever this is called from
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Checking if stylegan2 is installed
print('Checking if stylegan2 is installed...')
if not os.path.exists('src/stylegan2/pretrained_networks.py'):
    sys.exit('src/stylegan2 is missing')
print('OK')

# Checking hardware requirements
print()
print('Checking hardware requirements...', flush=True)
os.system('nvcc src/stylegan2/test_nvcc.cu -o test_nvcc -run')
