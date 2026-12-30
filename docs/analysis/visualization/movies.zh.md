# 视频 { #movies }

`mdapy.visualization.write_movie` 把一系列图片写成视频，例如一条轨迹的各帧。它使用 [FFmpeg](https://ffmpeg.org)，而 FFmpeg 不包含在 MDAPY 中。请用 `conda install ffmpeg`、`brew install ffmpeg` 或 `apt install ffmpeg` 安装，使它位于 `PATH` 中。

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

**使用生成器。** 请像例子中那样用生成器给出图片。这样，写视频时用到哪张图片才画哪张，长视频也不会占满内存。

**固定相机。** 请设置 `focus` 和 `span`。否则，相机会随每一帧的原子调整，视频就会跳动。

## 参数 { #parameters }

`write_movie(path, pictures, *, fps=30)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `path` | str 或路径对象 | | | 文件；FFmpeg 按后缀选择格式，例如 `.mp4` |
| `pictures` | (H, W, 3) 或 (H, W, 4) uint8 的可迭代对象 | | | 大小都相同的图像，例如 [`render`](rendering.md) 返回的图像 |
| `fps` | float64 | 30 | 1/s | 每秒的图片数 |

如果 FFmpeg 对所用的格式支持 H.264，视频就用 H.264 编码，`.mp4` 通常如此。播放器要求尺寸是偶数，所以尺寸为奇数的图片会加上边。视频没有透明度，所以画图片时请使用 `background`。

`.gif` 会不断循环播放，在网页和幻灯片中也是如此。它的 256 种颜色按图片选取。它比 `.mp4` 大得多，所以只适合几秒钟的视频。只有当 100/`fps` 是整数时，例如每秒 20 或 25 张图片，播放器才以正确的速度播放 GIF。

## 错误 { #errors }

`write_movie` 会抛出：

- `FileNotFoundError`：FFmpeg 不在 `PATH` 中；
- [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)：`fps` 不是正数，没有图片，某张图片不是图像或大小与第一张不同，或者图片超过 8192 × 4320 像素，即 H.264 的最大尺寸；
- [`CalculationFailed`](../../reference/api/utilities.md#mdapy.errors.CalculationFailed)：FFmpeg 运行失败；错误信息中有 FFmpeg 的输出。

## 另见 { #see-also }

- [振动与磁结构](vibrations-and-moments.md)制作声子和自旋波的视频，循环播放时看不出接缝。
- [穿越晶体的视频](../../examples/movie.md)用一个体系制作视频。

<!-- translated from 0c925f61b48e -->
