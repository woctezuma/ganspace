## Setup
1. Install anaconda or miniconda
2. Install git, then clone repository: `git clone https://github.com/woctezuma/ganspace/`
3. Create environment: `conda create -n ganspace python=3.7`
4. Activate environment: `conda activate ganspace`
5. Install dependencies: `conda env update -f environment.yml --prune`
6. Setup submodules: `git submodule update --init --recursive` (required: the BigGAN and StyleGAN2 model code lives in submodules)
7. Run command `python -c "import nltk; nltk.download('wordnet')"`

### Quick check
Run `python tests/steam_smoke_test.py` to verify that the model wrappers load and that the custom `steam` StyleGAN2 checkpoint is wired up correctly. This test uses randomly initialized weights, so it does not download any checkpoints and does not validate trained weights.

The full test suite (`tests/layerwise_z_test.py`, `tests/partial_forward_test.py`) downloads the real model checkpoints (several GB) on first run.

### Note on versions
`environment.yml` pins Python 3.7 and PyTorch 1.3 from 2020, and Python 3.7 is now end-of-life. The model code has also been verified to import and run on newer versions (Python 3.12, PyTorch 2.16, CPU-only with the native PyTorch fallbacks for the custom CUDA ops), installed with pip:
```
pip install torch torchvision numpy scipy scikit-learn scikit-image boto3 requests nltk pillow tqdm fbpca
```
The interactive viewer and the optional StyleGAN2 CUDA kernels still require the legacy setup described below.

### Interactive viewer
The interactive viewer (<i>interactive.py</i>) has the following dependencies:
- Glumpy
- PyCUDA with OpenGL support

#### Windows
Install included dependencies (downloaded from https://www.lfd.uci.edu/~gohlke/pythonlibs/):<br/> 
`pip install deps/windows/*`

#### Linux
1. Install CUDA toolkit (match the version in environment.yml)
2. Download pycuda sources from: https://pypi.org/project/pycuda/#files
3. Extract files: `tar -xzf pycuda-VERSION.tar.gz`
4. Configure: `python configure.py --cuda-enable-gl --cuda-root=/path/to/cuda`
5. Compile and install: `make install`
6. Install Glumpy: `pip install setuptools cython glumpy`

### StyleGAN2 setup (optional)
StyleGAN2 contains custom CUDA kernels for improved performance.<br>
Less performant native PyTorch fallbacks are used by default.
1. Install CUDA toolkit (match the version in environment.yml)
2. On Windows: install and open 'x64 Native Tools Command Prompt for VS 2017'
3. `conda activate ganspace`
4. `cd models/stylegan2/stylegan2-pytorch/op`
5. `python setup.py install`
6. Test: `python -c "import torch; import upfirdn2d_op; import fused; print('OK')"`
