# FuseMap-Agent: Multi-Agent AI Interface Tutorial

> **Note**: For the core FuseMap package tutorial, see: https://fusemap.readthedocs.io/en/latest/

## Part A: Installation

### Step 1: Clone the repository
```bash
git clone https://github.com/wanglab-broad/FuseMap.git
cd FuseMap
```

### Step 2: Download required data

| Data | Link | Location |
|------|------|----------|
| Pretrained model weights | [Google Drive](https://drive.google.com/drive/u/2/folders/1auybpmekWuW_G-7YPloJr-B96qiT1nFS) | `FuseMap/molCCF/` |
| Atlas molCCF data | [Google Drive](https://drive.google.com/file/d/15LIkQTridS_ATwDy6dejIdzbMm39sEv3/view?usp=sharing) | `FuseMap/agent_setup/atlas_data/` |
| Example datasets (optional) | [Google Drive](https://drive.google.com/drive/folders/1ZRIbHTd9TAjmtr3V6WLkvrY4iLF5SH_U?usp=drive_link) | Your choice |

After downloading the required model and atlas assets, verify the exact files
from the repository root:

```bash
sha256sum -c agent_setup/ASSET_SHA256SUMS
```

### Step 3: Set up environment and run
```bash
conda create -n fusemap python=3.10.16
conda activate fusemap
pip install fusemap
streamlit run app.py
```

#### Blackwell GPU setup

The workspace installation on `wanglabgpu01` uses a dedicated environment and
the checked-out repository instead of the PyPI package. The CUDA 11.7 stack in
the original package metadata predates RTX PRO 6000 Blackwell GPUs, so install
the CUDA 12.8 build first and prevent the editable install from replacing it:

```bash
conda activate /software/lsc/fusemap-env
python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r requirements-blackwell.txt
python -m pip install --no-deps -e .
CUDA_VISIBLE_DEVICES=0 python scripts/verify_blackwell_gpu.py
```

The verifier is intentionally strict: CUDA must be visible, PyTorch must carry
native support for the detected Blackwell compute capability, CUDA matrix
multiplication and a FuseMap model forward pass must succeed, and DGL must
construct the CPU-side graphs used by FuseMap. Do not treat a silent CPU
fallback as a successful GPU installation.

The Blackwell requirements also pin FuseMap's compatible LangChain/LangGraph
stack and install the SQLite checkpointer used to preserve agent conversation
history across Streamlit restarts.

Copy `.env.example` to `.env` only when local non-interactive credentials are
needed. Never commit `.env` or downloaded model/atlas assets.

### Step 4: Open in browser
Navigate to `http://localhost:xxxx` (port shown in terminal)

---

## Part B: Using the Interface

### Required API keys:
1. **OpenAI API key**: Required for the language model
2. **Tavily API key**: Free, get one at https://www.tavily.com/
3. **Base URL** (optional): Leave blank for default

### Example query:
```
How do the cell state changes in mouse hippocampus with Alzheimer's disease? 
I have measured spatial transcriptomics datasets of mouse brain with two 
Alzheimer's disease model at path '/path/to/data'. Save results at 'path/to/output'. 
Help me analyze the cell types.
```

### Outputs:
- All results saved to `path/to/output/`
- Final annotated data: `path/to/output/data/annotated_user_data.h5ad`
- To view HTML figures on remote SSH: `python3 -m http.server 8000`
