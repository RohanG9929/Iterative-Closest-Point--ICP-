# Iterative Closest Point (ICP) in Python

Lines up two overlapping 3D scans of the same scene. I wrote the ICP algorithm myself and used Open3D only to load and display the point clouds.

| | Original colours | Source and target coloured |
|---|---|---|
| **Before** | <img width="380" alt="Scans before ICP" src="https://user-images.githubusercontent.com/103215628/202779490-b3b28602-93d0-43b4-aeab-9a54bbe2b13b.png"> | <img width="380" alt="Scans before ICP, coloured by scan" src="https://user-images.githubusercontent.com/103215628/202779500-cee7ce27-b1ed-4562-a88a-8c8552106725.png"> |
| **After** | <img width="380" alt="Scans after ICP" src="https://user-images.githubusercontent.com/103215628/202779537-f25a8d4d-f048-4c3b-a3d6-65bb663829ab.png"> | <img width="380" alt="Scans after ICP, coloured by scan" src="https://user-images.githubusercontent.com/103215628/202779542-0b2d67b9-220e-4678-b065-72a8d331b585.png"> |

## How it works

1. Pair each point in the target with its nearest point in the source, using a KD-tree.
2. Find the rotation and translation that best align those pairs (orthogonal Procrustes).
3. Move the source by that amount and repeat until the error stops improving.

## Run it

```bash
pip install open3d scikit-learn scipy numpy
python ICP.py
```

It downloads Open3D's sample scans, shows them before alignment, then shows the result and prints the 4×4 transformation. Close the first window to start the alignment. Tested with Python 3.11.
