# ROCm-RAG-Vector: Billion-Scale Nearest Neighbor Search & Embedding Cache

Native GPU-Accelerated Vector Search & HNSW Indexing Engine Compiled for AMD ROCm

## Architecture Overview
Batched cosine similarity and inverted-file index (IVF-PQ) runner running directly on AMD GPU memory.

## AMD ROCm Hardware Integration
Engineered specifically to maximize compute throughput on AMD Instinct (MI210, MI250, MI300X) and Radeon GPUs utilizing PyTorch HIP:
- Native FP16 / BF16 mixed-precision pipeline
- Optimized memory transfer bypassing CPU host overhead
- Containerized deployment ready for ROCm 6.x

## Quick Start
```bash
git clone https://github.com/ctrlalt656-sketch/rocm-rag-vector-db.git
cd rocm-rag-vector-db
pip install -r requirements.txt
python benchmark.py
```

## Docker Execution
```bash
docker build -t rocm-rag-vector-db .
docker run --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined rocm-rag-vector-db
```

## License
MIT License. Maintained by ctrlalt656-sketch.
