# pointops

CUDA extensions providing `pointops._C.knn_query_cuda` and
`pointops._C.farthest_point_sampling_cuda`, derived from
[Pointcept](https://github.com/Pointcept/Pointcept) under the accompanying
MIT License (`LICENSE`).

Build after installing compatible PyTorch, CUDA Toolkit (`nvcc`), and C++ compiler versions:

```bash
python -m pip install ./third_party/pointops --no-build-isolation
```

Keep `LICENSE` and this notice when redistributing this source.
