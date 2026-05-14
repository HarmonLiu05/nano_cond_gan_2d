# nano_cond_gan_2d 简历写法

## 一句话版本

实现了一个基于 PyTorch 的 2D Conditional GAN 教学项目，在 MNIST 上完成 `z + label -> digit image` 的条件生成，并可视化 GAN 从噪声到数字图像的训练过程。

## 简历项目条目

**Nano Conditional GAN for MNIST Digit Generation**

- 使用 PyTorch 从零实现 2D Conditional GAN，包含条件生成器 `G(z, y)` 与条件判别器 `D(x, y)`，支持按数字标签 `0-9` 控制生成结果。
- 设计生成器结构：`label embedding + latent z` 拼接后投影为 `7x7` 特征图，并通过转置卷积逐步上采样到 `28x28` 灰度图。
- 设计判别器结构：将标签 embedding 映射为 `28x28` 条件图，与输入图像按通道拼接后进行真假判别。
- 实现完整 GAN 训练流程，包括对抗损失、生成器/判别器交替优化、checkpoint 保存、固定 latent 采样和训练过程 GIF 可视化。
- 在 MNIST 数据集上完成条件生成实验，最终模型能够按标签生成 `0-9` 数字，并输出 1 行 10 列的条件采样结果。

## 更精简的简历版本

- 从零实现 PyTorch 版 2D Conditional GAN，在 MNIST 上完成按标签控制的数字生成任务。
- 构建 `G(z, label)` 与 `D(image, label)` 双网络训练框架，使用 BCE adversarial loss 进行生成器/判别器交替优化。
- 添加训练过程可视化、checkpoint 保存和固定采样脚本，生成从噪声到数字的动态 GIF 与最终 `0-9` 条件采样图。

## 技术关键词

```text
PyTorch, GAN, Conditional GAN, DCGAN, MNIST, adversarial training,
ConvTranspose2d, label embedding, BCEWithLogitsLoss, checkpointing,
training visualization
```

## 面试中可以这样讲

这个项目是我为了理解 3D GAN 前置知识做的一个 2D 条件 GAN。生成器不是输入图片，而是输入随机 latent `z` 和数字标签 `label`。`label` 先经过 embedding，然后和 `z` 拼接，经过 Linear 投影成 `7x7` 小特征图，再用转置卷积上采样到 `28x28` 图片。

判别器同时接收图片和标签。为了让判别器知道条件，我把标签 embedding 映射成一张 `28x28` 的 label map，再和图片在 channel 维度拼接，所以判别器判断的不只是“这张图真不真”，还包括“这张图是否符合这个 label”。

训练时先更新判别器，让它区分真实 MNIST 图片和生成图片；再更新生成器，让生成图片尽量骗过判别器。项目里还固定了一组 `z` 和 `label`，每隔一定 step 保存采样图，最后合成 GIF 观察模型从噪声逐渐生成数字的过程。

## 可以强调的学习收获

- 理解了 GAN 和 diffusion 的训练差异：GAN 是生成器和判别器对抗，diffusion 是 U-Net 预测噪声。
- 理解了条件生成的最小实现：条件不只喂给生成器，也要喂给判别器。
- 理解了生成器里 `z -> feature map -> image` 的形状变化。
- 理解了 `ConvTranspose2d` 在生成器中作为可学习上采样层的作用。
- 为后续学习 3D GAN 打基础：2D GAN 的 `G -> image` 可以扩展为 3D GAN 的 `G -> 3D representation -> renderer -> image`。

## 项目结果描述

项目输出包括：

- 训练过程 GIF：展示模型从噪声逐步生成数字图像。
- 最终采样图：1 行 10 列，对应标签 `0-9` 的条件生成结果。
- 可复现实验脚本：训练、采样、测试和 checkpoint 保存。

## 如果简历空间很少

```text
Nano Conditional GAN：基于 PyTorch 从零实现条件 GAN，在 MNIST 上完成 `z + label -> digit image` 的可控生成；实现 G/D 交替训练、label embedding 条件注入、checkpoint 与训练过程 GIF 可视化，为后续 3D GAN 学习打基础。
```
