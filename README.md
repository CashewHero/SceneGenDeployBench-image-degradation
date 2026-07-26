# SceneGenDeployBench-image-degradation

Reproducible, on-the-fly image degradation for SceneGenDeployBench. The runner consumes `inputs.data.<sample>.image` and reports a degraded image under the same sample and `image` data type, allowing any later generator to consume it.

The concrete operation and its settings are flat per-job parameters:

```yaml
degradation: gaussian_blur
sigma_px: 2.0
```

Supported settings:

- `none`: no additional setting
- `gaussian_blur`: `sigma_px`, optional `wrap_horizontal=auto|true|false`
- `gaussian_noise`: `std`, `seed`
- `exposure`: `stops`
- `contrast`: `factor`
- `jpeg`: `quality`
- `downsample`: `scale`

Noise is deterministic when given a `seed`. Gaussian blur automatically wraps horizontally for equirectangular dataset samples.

Output filenames use the degradation type plus a short deterministic parameter hash, such as `frame_000001-gaussian_blur-a1b2c3d4.png`. Different variants do not overwrite one another; the reusable data type remains `image`.

Build and smoke test:

```bash
runner_wrapper/localtest.sh smoke
```

Or build the local image directly:

```bash
docker build -f runner_wrapper/Dockerfile \
  -t scenegendeploybench-image-degradation:local .
```

Without a pipeline, one degradation job can be added directly with:

```bash
deploybench job add --dataset <dataset-or-sample> \
  --runner image_degradation \
  --set degradation=gaussian_blur \
  --set sigma_px=2.0
```

See [runner_wrapper/README.md](runner_wrapper/README.md) for the shared runner workflow.
