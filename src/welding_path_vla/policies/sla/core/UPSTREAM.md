# SLA JAX 核心来源

来源：<https://github.com/OpenHelix-Team/Spatial-Forcing> 的 SLA/src/openpi，提交 `18896e757647ed9c2a68816b35a7100afda6e287`。预训练权重来源为 `haofuly/SLA_base`，固定 revision `5bbdf3012ab643554aa2eb83ddeae9ace3dce476`。代码保留随附 Apache-2.0 LICENSE、原始版权头及 LICENSE_GEMMA.txt；模型权重的使用条款独立于本目录源码许可。

## 本地改动

- 包导入改为项目私有命名空间；删除 PyTorch、FAST、深度/点云、相机标定及联网词表下载路径。
- 保留 Pi0/Pi0.5 参数树、SigLIP、Gemma、Flow Matching 及采样计算。Gemma 内部通用 hidden-capture 接口保留以避免改变扫描结构，本项目没有教师、projector 或辅助损失。
- LoRA 所有 B 因子零初始化；LoRA 冻结规则另外冻结 SigLIP，保留语言适配器和动作专家可训练。
- compute_loss 的可选 action_mask 对有效维度和时间元素作精确归约；不传 mask 时与上游一致。
- tokenizer 使用显式本地 SentencePiece 文件，不自动访问网络。
- image_tools 与 array_typing 仅保留 JAX 路径；sharding 保留上游单机/多机计算布局。

该目录仅作为惰性导入的可选 JAX 后端，不安装或替换系统 transformers，也不依赖工作区相邻 SLA checkout。
