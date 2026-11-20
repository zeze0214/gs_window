# gs_window map files

Map data for the `main` branch (session 2026-11-13_classroom). Kept on this separate branch so that `main` stays small.

| Path | Contents |
|---|---|
| `ply/scene_{50k,100k,200k,300k}_sh0.ply` | 3DGS maps (metric, map frame, SH degree 0), input of `renderer/pack.py` |
| `gsw/scene_{50k,100k,200k,300k}_sh0.gsw` | Scene files for the board renderer, made by `renderer/pack.py` with `renderer/device_profile.yaml` |
| `scene_meta.json` | Map description (screen size and position, eye volume) used when the files were made |

The screen size and position in `scene_meta.json` are provisional. When they change, the `.gsw` files have to be made again from the `.ply` files.

Get only this branch:

```bash
git clone --single-branch --branch maps git@github.com:zeze0214/gs_window.git gs_window_maps
```

Get `main` without this branch:

```bash
git clone --single-branch --branch main git@github.com:zeze0214/gs_window.git
```
