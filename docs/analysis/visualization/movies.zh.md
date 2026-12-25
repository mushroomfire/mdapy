# 视频 { #movies }

`mdapy.visualization.write_movie` 用 [FFmpeg](https://ffmpeg.org) 把图片写成视频，FFmpeg 必须在 `PATH` 中：`conda install ffmpeg`、`brew install ffmpeg` 或 `apt install ffmpeg`。MDAPY 不自带它。

<!-- skip-test -->
```python
from mdapy.io import read_trajectory
from mdapy.visualization import render, write_movie

frames = read_trajectory("run.dump")
camera = dict(view="iso", focus=(50.0, 50.0, 50.0), span=150.0)
pictures = (
    render(frame, width=1280, height=720, device="auto", **camera) for frame in frames
)
write_movie("run.mp4", pictures, fps=30)
```

像这里一样以生成器给出图片：每张图在视频需要时才绘制，因此长视频不会全部保存在内存中。用 `focus` 和 `span` 固定画面范围，否则每张图按自己的原子取景，视频会跳动。

## 参数 { #parameters }

`write_movie(path, pictures, *, fps=30)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `path` | str or path-like | | | 文件；其后缀（如 `.mp4`）告诉 FFmpeg 格式 |
| `pictures` | iterable of (H, W, 3) or (H, W, 4) uint8 | | | 大小相同的 (H, W, 3) 或 (H, W, 4) uint8 图像，如 [`render`](rendering.md) 给出的 |
| `fps` | float64 | 30 | 1/s | 每秒图片数 |

FFmpeg 支持时视频为 H.264，这是 `.mp4` 的常用选择；奇数尺寸的图像会填充为偶数尺寸以便播放器播放。绘制图片时请带 `background`：视频没有透明度。

## 错误 { #errors }

`write_movie` 抛出：

- FFmpeg 不在 `PATH` 中时抛出 `FileNotFoundError`；
- `fps` 不为正、没有图片、某张图片不是与第一张同样大小的图像，或它们超过 8192 × 4320 像素（H.264 的最大尺寸）时抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)；
- FFmpeg 失败时抛出 [`CalculationFailed`](../../reference/api/utilities.md#mdapy.errors.CalculationFailed)，附带它的输出。

教程[穿越晶体的视频](../../examples/movie.md)由一个体系制作视频。

<!-- translated from 0585b19eeeb9 -->
