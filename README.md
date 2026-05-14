# nano_cond_gan_2d

## 训练结果

**训练过程**：

![training progress](assets/training_progress.gif)

**最终采样结果**：

![final samples](assets/final_samples.png)

这是一个用于学习 **2D Conditional GAN** 的最小 PyTorch 项目。

目标任务固定为 MNIST 条件生成：

```text
Generator:
    z + digit_label -> image

Discriminator:
    image + digit_label -> real/fake logit
```

它不是 diffusion，也不是 Stable Diffusion 那种 U-Net 去噪模型。它是 GAN：

```text
G 负责造假图
D 负责判断真图/假图
G 和 D 通过 adversarial loss 对抗训练
```

## 参考思想

这个项目保留两个经典思想的最小核心：

- Conditional GAN, Mirza & Osindero 2014：把条件 `y` 同时喂给生成器和判别器。
- DCGAN, Radford et al. 2015：用卷积/反卷积结构做图像 GAN。

论文入口：

- Conditional Generative Adversarial Nets: https://arxiv.org/abs/1411.1784
- DCGAN: https://arxiv.org/abs/1511.06434

## 项目结构

```text
nano_cond_gan/
  __init__.py
  models.py          # G 和 D，中文 shape 注释最多，建议先读

tests/
  test_models.py     # 模型 shape 和 condition 生效测试

train_mnist.py       # 训练 MNIST 条件 GAN
sample.py            # 从 checkpoint 采样
requirements.txt
README.md
```

## 核心网络

### Generator

代码位置：

```text
nano_cond_gan/models.py
ConditionalGenerator
```

数据流：

```text
z:          [B, z_dim]
label:      [B]
label_emb:  [B, label_dim]

concat:
    [B, z_dim + label_dim]

Linear:
    [B, base_channels*4*7*7]

reshape:
    [B, base_channels*4, 7, 7]

ConvTranspose2d:
    [B, base_channels*2, 14, 14]

ConvTranspose2d:
    [B, base_channels, 28, 28]

Conv2d + Tanh:
    [B, 1, 28, 28]
```

一句话：

```text
label 控制生成哪个数字，z 控制这个数字的具体写法。
```

### Discriminator

代码位置：

```text
nano_cond_gan/models.py
ConditionalDiscriminator
```

数据流：

```text
image:      [B, 1, 28, 28]
label:      [B]
label_emb:  [B, label_dim]

label_to_map:
    [B, 1, 28, 28]

concat(image, label_map):
    [B, 2, 28, 28]

Conv2d:
    [B, base_channels, 14, 14]

Conv2d:
    [B, base_channels*2, 7, 7]

flatten:
    [B, base_channels*2*7*7]

Linear:
    [B]
```

判别器不是只看图片真假，而是看：

```text
这张图是否像真实图片，并且是否符合这个 label。
```

例如：

```text
图片像 8，但 label 是 1
```

理论上 D 应该判它为 fake。

## 安装

如果你当前环境已经有 PyTorch / torchvision，可以直接运行。

```powershell
cd C:\Users\liuhe\Downloads\learn\nano_cond_gan_2d
python -m pytest tests -q
```

如果缺依赖：

```powershell
pip install -r requirements.txt
```

## 快速 Smoke Test

只跑 2 步训练，确认代码、数据下载、checkpoint、采样图都正常：

```powershell
python train_mnist.py --device cuda --epochs 1 --max-steps 2 --batch-size 32 --num-workers 0 --sample-every 1 --sample-rows 1
```

输出：

```text
outputs/samples_step_000001.png
outputs/samples_step_000002.png
outputs/samples_final.png
checkpoints/nano_cgan_mnist.pt
```

## 正常训练

RTX 4050 Laptop 6GB 可以从这个配置开始：

```powershell
python train_mnist.py --device cuda --epochs 5 --batch-size 128 --num-workers 0
```

如果显存紧张：

```powershell
python train_mnist.py --device cuda --epochs 5 --batch-size 64 --base-channels 48 --num-workers 0
```

如果想看更快的反馈：

```powershell
python train_mnist.py --device cuda --epochs 3 --batch-size 128 --sample-every 100 --num-workers 0
```

如果希望训练过程中保存的采样图是 **1 行 10 列**，加：

```powershell
--sample-rows 1
```

例如：

```powershell
python train_mnist.py --device cuda --epochs 5 --batch-size 128 --sample-every 100 --sample-rows 1 --num-workers 0
```

## 从 checkpoint 采样

```powershell
python sample.py --device cuda --checkpoint checkpoints/nano_cgan_mnist.pt --out outputs/sample_digits.png
```

输出图片每行都是 `0-9` 条件生成结果。

## 和 nanoSD1.5 的区别

 `nanoSD1.5` 是 diffusion：

```text
noisy_latents + timestep + text_embeddings
-> U-Net
-> pred_noise

loss = MSE(pred_noise, true_noise)
```

这个项目是 GAN：

```text
z + label
-> Generator
-> fake image

real/fake image + label
-> Discriminator
-> real/fake logit

loss = adversarial BCE loss
```

核心区别：

| 项目 | nano_cond_gan_2d | nanoSD1.5 |
|---|---|---|
| 训练方式 | 对抗训练 | 噪声预测 |
| 主网络 | G + D | U-Net |
| 生成过程 | 一次 forward | 多步 denoise |
| condition | 数字 label | 文本 embedding |
| loss | BCE adversarial loss | MSE noise loss |

## 下一步怎么接 3D GAN

这个项目学的是：

```text
GAN 训练框架
```

下一步做 3D GAN 时，不是把 D 改掉就完事，而是把 G 的内部从：

```text
z + label -> 2D image
```

换成：

```text
z + camera -> 3D representation -> renderer -> image
```

例如：

```text
nanoEG3D:
    z -> tri-plane
    camera rays -> volume rendering -> image

nanoNext3D:
    z -> neural texture
    mesh rasterization -> tri-plane
    camera rays -> volume rendering -> image

nanoAGORA:
    z -> Gaussian attributes
    camera -> 3DGS splatting -> image
```

GAN 的训练框架不变：

```text
G 生成图片
D 判断真/假
```

只是 G 的内部从 2D CNN 升级成 3D-aware generator。
