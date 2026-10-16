# momo

Differentiable, anatomy-conditioned motion models in PyTorch.

```bash
pip install momo-torch            # core: models, field operations, fitting
pip install "momo-torch[sitk]"    # geometry preprocessing from SimpleITK masks
pip install "momo-torch[legacy]"  # CuPy propagation of anatomical bases (CUDA)
```

```python
import momo

model = momo.DifferentiableThoraxAbdomenMotion(geometry)
fields = model(phases)  # (P, D, H, W, 3) forward fields in world/LPS mm
```

- [Thorax/abdomen motion](docs/differentiable-motion.md)
- [Pelvis motion](docs/differentiable-pelvis.md)

Extracted from [simcbctgenerator](https://github.com/openvoxelmed/simcbctgenerator).
