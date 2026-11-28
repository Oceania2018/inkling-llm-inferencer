#!/usr/bin/env bash
# Fetch the upstream reference implementations of Inkling 2 (loop) into reference/ (not committed).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reference
raw() { gh api "repos/$1/contents/$2" -H "Accept: application/vnd.github.raw" > "reference/$3"; }
T=src/transformers
raw huggingface/transformers "$T/models/inkling2/modeling_inkling2.py" hf_modeling_inkling2.py
raw huggingface/transformers "$T/models/inkling2/modular_inkling2.py" hf_modular_inkling2.py
raw huggingface/transformers "$T/models/inkling2_loop/modeling_inkling2_loop.py" hf_modeling_inkling2_loop.py
raw huggingface/transformers "$T/models/inkling2_loop/modular_inkling2_loop.py" hf_modular_inkling2_loop.py
raw huggingface/transformers "$T/models/inkling2_loop/configuration_inkling2_loop.py" hf_configuration_inkling2_loop.py
raw huggingface/transformers "$T/conversion_mapping.py" hf_conversion_mapping.py
raw huggingface/transformers "$T/core_model_loading.py" hf_core_model_loading.py
raw ggml-org/llama.cpp src/models/inkling2-loop.cpp llamacpp_inkling2-loop.cpp
raw ggml-org/llama.cpp conversion/inkling2.py llamacpp_conversion_inkling2.py
ls -l reference
