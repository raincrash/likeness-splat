# The `.lsplat` avatar file

Written by [`trainer/likeness_splat/export.py`](../trainer/likeness_splat/export.py), read by
[`src/format.ts`](../src/format.ts). Little-endian throughout.

| Bytes | Content |
|---|---|
| 8 | Magic `LSPLAT01` |
| 4 | Header length in bytes (uint32) |
| n | Header: UTF-8 JSON, padded with spaces to a multiple of 4 |
| … | Arrays, each at `header.arrays[name].offset` from the end of the header, 4-byte aligned |

## Header

| Field | |
|---|---|
| `version` | 1 |
| `count` | Number of Gaussians, N |
| `parts` | ICT mesh parts the Gaussians are bound to |
| `triangleCount` | Number of bound triangles: the ICT triangles of `parts`, part by part, in `ict.json` order |
| `expressionNames` | The ICT expression order the avatar was trained with (must match the face model) |
| `identity` | ICT identity coefficients of the trained face |
| `arrays` | `{ name: { dtype, offset, shape } }` |
| `sh1Scale` | Optional: dequantisation scale of `sh1` |
| `expressionCorrection` | Optional: `{ gain, bias }`, per expression; tracked weights are mapped to `w · gain + bias` (clamped to −0.2…1.2) before posing |

Training metadata (`trainedOn`, `testPsnr`) may follow.

## Arrays

| Name | Type | Shape | |
|---|---|---|---|
| `tri` | uint32 | N | Bound-triangle index |
| `mean` | float32 | N × 3 | Local mean, in triangle units |
| `quat` | float32 | N × 4 | Local rotation, unit quaternion (w, x, y, z) |
| `scale` | float32 | N × 3 | Local scale, linear, in triangle units |
| `color` | uint8 | N × 3 | sRGB colour |
| `opacity` | uint8 | N | Opacity × 255 |
| `sh1` | int8 | N × 3 × 3 | Optional view-dependent colour: `colour += Aᵀ d`, A = `sh1 · sh1Scale / 127` (rows for d.x, d.y, d.z; RGB each), d the unit direction from the camera to the Gaussian in model space |

Placement in a triangle is described in [How it works](how-it-works.md#binding-gaussians-to-triangles).

Sizes: about 58 bytes per Gaussian with view-dependent colour (5.1 MB for 89k, 9.8 MB for 172k).
