#!/usr/bin/env bash


cd /workspace || exit 1

MODELS="saul_7b biomistral_7b qwen25_math_7b adaptllm_finance"
EXTRA_FLAGS=""   

for m in $MODELS; do
  echo "=== START $m $(date)"
  python run_specialists.py --models "$m" $EXTRA_FLAGS
  echo "=== END $m $(date)"
  rm -rf ~/.cache/huggingface/hub/models--*   
done

echo "=== ALL DONE $(date)"
python -c "import shutil; shutil.make_archive('/workspace/specialist_outputs', 'zip', '/workspace/specialist_outputs')"
echo "=== ZIPPED /workspace/specialist_outputs.zip $(date)"