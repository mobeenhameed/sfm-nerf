# Structure from motion and NeRF

WPI team project by Mobeen Hameed and Lev Giffune. Phase 1 reconstructs a sparse scene and camera poses from five calibrated images with supplied feature correspondences. Phase 2 contains the separate NeRF experiments.

[Reconstruction walkthrough](docs/portfolio/sfm-reconstruction.mp4) · [Reconstruction poster](docs/portfolio/sfm-reconstruction.webp) · [Example run metrics](docs/portfolio/metrics.json)

[![Reconstructed Unity Hall point cloud and final reprojection error](docs/portfolio/sfm-reconstruction.webp)](docs/portfolio/sfm-reconstruction.mp4)

The saved SfM run registered **five cameras** and reconstructed **3,283 points**. Final reprojection RMSE was **1.61 px** over **7,695 accepted observations**.

![Reconstructed point cloud rotating with the five recovered camera frustums](docs/portfolio/sfm-pointcloud.gif)

*The 3,283 triangulated points colored from the source images, with the five recovered camera poses in green, from the `--seed 7` run below.*

| Stage | Method |
| --- | --- |
| Two-view geometry | Fundamental matrix with RANSAC, essential matrix from the calibration, pose disambiguation by cheirality |
| Triangulation | Linear, then non-linear refinement of reprojection error |
| New views | PnP RANSAC, then non-linear pose refinement |
| Refinement | Sparse bundle adjustment over all poses and points |

## Run the five-view reconstruction

With Python 3.11, from the repository root:

```sh
python -m pip install -r Phase1/requirements.txt
python Phase1/Wrapper.py --output-dir results/sfm --seed 7
python Phase1/TestDataSmoke.py
python Phase1/TestPnPPipeline.py
```

The pipeline estimates the two-view geometry, triangulates points, registers additional views with PnP RANSAC, and refines the poses and points with sparse bundle adjustment. The example writes reprojection overlays, `reconstruction.npz` (points and camera centers), and `metrics.json`.

The reported RMSE is the square root of the mean squared 2D reprojection distance in pixels. Each bundle-adjustment row compares the same accepted observations before and after refinement. The in-pipeline gate rejects high-error correspondences. These are fit errors on the input observations. Scale is arbitrary and the demonstration uses a sparse point cloud.

The smoke tests cover two-view geometry on the supplied data and camera registration on synthetic points with injected outliers.

## Novel-view synthesis

[Phase 2](Phase2) uses positional encoding, ray sampling, volume rendering, and coarse-to-fine sampling to learn a radiance field. The montage shows archived model outputs.

![Three archived views rendered by the NeRF implementation](docs/portfolio/nerf-example.webp)

After obtaining the scene images and a compatible checkpoint, the [NeRF wrapper](Phase2/Wrapper.py) can render a held-out split. The [training script](train_lego.sh) records the original run arguments. The archived SfM error above is unrelated to NeRF image quality.

## Cluster jobs

Submit the shell scripts with sbatch from the repository root after activating the project environment. Supply your cluster account, partition and GPU settings at submission time. The resource requests in these scripts reflect the original training runs.

For custom COLMAP datasets, obtain [the conversion utility](https://github.com/NVlabs/instant-ngp/blob/master/scripts/colmap2nerf.py) separately from NVIDIA. Pass its transforms.json output to [the split preparation script](Phase2/prepare_blender_splits.py).
