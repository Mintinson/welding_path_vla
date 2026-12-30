---
excalidraw-plugin: parsed
tags: [excalidraw, ms-vla, welding]
---

# Excalidraw Data

## Text Elements
MS-VLA ^vm000003

焊接轨迹策略网络 ^vm000004

E5  非对称视觉编码 ^vm000006

前向数据流 ^vm000008

状态与迭代反馈 ^vm000010

训练与评价 ^vm000012

全局与腕部全图  ·  224 × 224 ^vm000020

共享 DINOv2-L + SigLIP ^vm000021

末端 4 个块按视角分别训练 LoRA ^vm000022

任务指令 + 方向 ^vm000029

Qwen 分词  ·  最多 160 ^vm000030

当前状态 + 短时运动 ^vm000038

13 维 + 34 维  ·  最近 0.4 s ^vm000039

腕部原图 ROI  ·  336 × 336 ^vm000047

固定裁剪 256 × 256 后缩放 ^vm000048

复用腕部 DINO 和腕部 LoRA ^vm000049

几何路径 ^vm000052

G ^vm000054

2 × 256 块 ^vm000073

DINO 稠密几何编码 ^vm000074

二维坐标 + 相机身份编码 ^vm000075

512 × 672  ·  保留空间位置 ^vm000076

语义路径 ^vm000079

Prismatic 投影前分路处理 ^vm000081

全局 256 → 64 ^vm000083

腕部保留 256 ^vm000085

320 个视觉 token + 文本 + 状态 + 运动 ^vm000086

Qwen2.5-0.5B 上下文流 ^vm000089

前 16 层  ·  宽度 896  ·  冻结 ^vm000090

五类观测摘要 ^vm000092

双路 DINO、语言、状态、运动 ^vm000093

M ^vm000096

门控任务记忆 ^vm000097

8 × 256 维记忆  →  256 维读出 ^vm000098

每次新决策更新一次 ^vm000099

R ^vm000102

局部网格  ·  24 × 24 = 576 ^vm000103

语言与记忆引导 8 × 512 维控制查询 ^vm000104

C ^vm000107

512 维控制特征 ^vm000108

观测 128 ^vm000110

记忆 128 ^vm000112

腕部局部 256 ^vm000114

投影至 672 维，注入所有动作位置 ^vm000115

交织式动作专家 ^vm000117

16 层  ·  宽度 672  ·  SA 与 CA 交替 8 组 ^vm000118

G ^vm000121

分视角注意力 ^vm000122

全局、腕部各自归一化 ^vm000123

SA   联合自注意力 ^vm000125

读取上下文、当前及更早的动作 ^vm000126

逐动作视角路由 ^vm000128

动作隐状态 + 语言 + 记忆 ^vm000129

CA   交叉注意力 ^vm000132

三路相加后投影 ^vm000133

加权几何 ^vm000134

全局与腕部按权重融合 ^vm000135

独立任务条件 ^vm000136

文本、状态和运动 ^vm000137

局部几何 ^vm000138

门控读取 576 个局部块 ^vm000139

+ ^vm000140

+ ^vm000141

R ^vm000143

流匹配  ·  动作与时间编码 ^vm000145

带噪动作块 + 去噪时刻 t ^vm000146

拼接时间编码，融合控制特征 ^vm000147

20 个动作 token × 672 维 ^vm000148

V ^vm000151

速度场预测与欧拉积分 ^vm000152

从高斯噪声开始  ·  t 从 1 到 0 ^vm000153

整块更新 10 轮  ·  复用 KV 缓存 ^vm000154

20 × 9  相对动作块 ^vm000156

3 维平移 + 6 维旋转  ·  约 1 s ^vm000157

还原世界系目标 ^vm000159

反归一化  ·  共享当前 TCP 锚点 ^vm000160

执行前 8 步 ^vm000162

再次观测 ^vm000184

20 Hz 采样  ·  约 0.4 s 后再决策 ^vm000185

双视角权重 ^vm000210

动作输入 ^vm000213

A ^vm000219

监督学习 ^vm000220

E5  ·  预热 16 个决策，再对 16 个决策反向传播 ^vm000221

M ^vm000224

阶段、进度与完成概率预测 ^vm000225

辅助损失权重依次为 0.10、0.10、0.05 ^vm000226

V ^vm000229

流匹配损失 ^vm000230

目标速度 = 噪声 − 专家动作 ^vm000231

总损失 = 流匹配损失 + 记忆辅助损失 ^vm000232

+ ^vm000233

B ^vm000235

FlexRLT 仿真强化学习 ^vm000236

冻结基座  ·  仅更新 Actor 与双 Critic ^vm000237

E6   E0 动作展平  ·  180 维 ^vm000239

C ^vm000241

E7   E5 控制特征  ·  512 维 ^vm000242

另输入状态、方向与 8 步参考动作 ^vm000243

Actor ^vm000245

修正 8 步动作 ^vm000246

限制与参考块的偏差 ^vm000247

仿真执行  →  奖励与回放 ^vm000249

双 Critic 估计长期收益 ^vm000251

相同字母表示同一路数据 ^vm000256

G ^vm000258

双路几何 ^vm000259

M ^vm000261

任务记忆 ^vm000262

R ^vm000264

腕部局部特征 ^vm000265

C ^vm000267

控制特征 ^vm000268

V ^vm000270

预测速度场 ^vm000271

%%
## Drawing
```json
{
  "type": "excalidraw",
  "version": 2,
  "source": "https://excalidraw.com",
  "elements": [
    {
      "type": "line",
      "version": 1,
      "versionNonce": 23474,
      "id": "vm000000",
      "x": 65,
      "y": 39,
      "width": 64,
      "height": 20,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 5,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80073,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          32,
          -10
        ],
        [
          64,
          0
        ],
        [
          32,
          10
        ],
        [
          0,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": null,
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "line",
      "version": 1,
      "versionNonce": 23475,
      "id": "vm000001",
      "x": 65,
      "y": 56,
      "width": 64,
      "height": 20,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 5,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80074,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          32,
          -10
        ],
        [
          64,
          0
        ],
        [
          32,
          10
        ],
        [
          0,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": null,
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "line",
      "version": 1,
      "versionNonce": 23476,
      "id": "vm000002",
      "x": 65,
      "y": 73,
      "width": 64,
      "height": 20,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 5,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80075,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          32,
          -10
        ],
        [
          64,
          0
        ],
        [
          32,
          10
        ],
        [
          0,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": null,
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23477,
      "id": "vm000003",
      "x": 156,
      "y": 23.875,
      "width": 195,
      "height": 66.25,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80076,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "MS-VLA",
      "originalText": "MS-VLA",
      "fontSize": 53,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23478,
      "id": "vm000004",
      "x": 393,
      "y": 30.125,
      "width": 344,
      "height": 53.75,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80077,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "焊接轨迹策略网络",
      "originalText": "焊接轨迹策略网络",
      "fontSize": 43,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23479,
      "id": "vm000005",
      "x": 783,
      "y": 32,
      "width": 2,
      "height": 51,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#D8E3EB",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80078,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23480,
      "id": "vm000006",
      "x": 811,
      "y": 39.125,
      "width": 234,
      "height": 33.75,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80079,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "E5  非对称视觉编码",
      "originalText": "E5  非对称视觉编码",
      "fontSize": 27,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23481,
      "id": "vm000007",
      "x": 1270,
      "y": 56,
      "width": 66,
      "height": 0,
      "angle": 0,
      "strokeColor": "#465F78",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.3,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80080,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          66,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23482,
      "id": "vm000008",
      "x": 1352,
      "y": 40.625,
      "width": 115,
      "height": 28.75,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80081,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "前向数据流",
      "originalText": "前向数据流",
      "fontSize": 23,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23483,
      "id": "vm000009",
      "x": 1495,
      "y": 56,
      "width": 66,
      "height": 0,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.3,
      "strokeStyle": "dashed",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80082,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          66,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23484,
      "id": "vm000010",
      "x": 1577,
      "y": 40.625,
      "width": 161,
      "height": 28.75,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80083,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "状态与迭代反馈",
      "originalText": "状态与迭代反馈",
      "fontSize": 23,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23485,
      "id": "vm000011",
      "x": 1800,
      "y": 56,
      "width": 66,
      "height": 0,
      "angle": 0,
      "strokeColor": "#AD3963",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.3,
      "strokeStyle": "dashed",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80084,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          66,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23486,
      "id": "vm000012",
      "x": 1882,
      "y": 40.625,
      "width": 115,
      "height": 28.75,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80085,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "训练与评价",
      "originalText": "训练与评价",
      "fontSize": 23,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23487,
      "id": "vm000013",
      "x": 64,
      "y": 111,
      "width": 2112,
      "height": 2,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#D8E3EB",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "title"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80086,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23488,
      "id": "vm000014",
      "x": 64,
      "y": 150,
      "width": 606,
      "height": 136,
      "angle": 0,
      "strokeColor": "#AFCBF4",
      "backgroundColor": "#EBF3FF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "vision"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80087,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000186",
          "type": "arrow"
        },
        {
          "id": "vm000187",
          "type": "arrow"
        },
        {
          "id": "vm000190",
          "type": "arrow"
        },
        {
          "id": "vm000272",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23489,
      "id": "vm000015",
      "x": 92,
      "y": 198,
      "width": 62,
      "height": 44,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "#EBF3FF",
      "fillStyle": "solid",
      "strokeWidth": 3,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "vision"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 7
      },
      "seed": 80088,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23490,
      "id": "vm000016",
      "x": 105,
      "y": 190,
      "width": 27,
      "height": 11,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#2B5FC1",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "vision"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80089,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23491,
      "id": "vm000017",
      "x": 109,
      "y": 206,
      "width": 28,
      "height": 28,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 3,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "vision"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80090,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23492,
      "id": "vm000018",
      "x": 117,
      "y": 214,
      "width": 12,
      "height": 12,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#2B5FC1",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "vision"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80091,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23493,
      "id": "vm000019",
      "x": 142.4,
      "y": 204.4,
      "width": 5.2,
      "height": 5.2,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#2B5FC1",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "vision"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80092,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23494,
      "id": "vm000020",
      "x": 184,
      "y": 162.125,
      "width": 375,
      "height": 33.75,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "vision"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80093,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "全局与腕部全图  ·  224 × 224",
      "originalText": "全局与腕部全图  ·  224 × 224",
      "fontSize": 27,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23495,
      "id": "vm000021",
      "x": 184,
      "y": 208.25,
      "width": 243,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "vision"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80094,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "共享 DINOv2-L + SigLIP",
      "originalText": "共享 DINOv2-L + SigLIP",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23496,
      "id": "vm000022",
      "x": 184,
      "y": 246.5,
      "width": 292,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "vision"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80095,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "末端 4 个块按视角分别训练 LoRA",
      "originalText": "末端 4 个块按视角分别训练 LoRA",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23497,
      "id": "vm000023",
      "x": 730,
      "y": 150,
      "width": 792,
      "height": 136,
      "angle": 0,
      "strokeColor": "#AFCBF4",
      "backgroundColor": "#EBF3FF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80096,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000188",
          "type": "arrow"
        },
        {
          "id": "vm000189",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23498,
      "id": "vm000024",
      "x": 756,
      "y": 192,
      "width": 54,
      "height": 42,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "#EBF3FF",
      "fillStyle": "solid",
      "strokeWidth": 2.6,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 6
      },
      "seed": 80097,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23499,
      "id": "vm000025",
      "x": 766,
      "y": 201,
      "width": 32,
      "height": 3,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#2B5FC1",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 1
      },
      "seed": 80098,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23500,
      "id": "vm000026",
      "x": 766,
      "y": 211,
      "width": 26,
      "height": 3,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#2B5FC1",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 1
      },
      "seed": 80099,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23501,
      "id": "vm000027",
      "x": 766,
      "y": 221,
      "width": 18,
      "height": 3,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#2B5FC1",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 1
      },
      "seed": 80100,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "line",
      "version": 1,
      "versionNonce": 23502,
      "id": "vm000028",
      "x": 768,
      "y": 233,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 2.5,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80101,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          13
        ],
        [
          13,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": null,
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23503,
      "id": "vm000029",
      "x": 832,
      "y": 175.125,
      "width": 190,
      "height": 33.75,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80102,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "任务指令 + 方向",
      "originalText": "任务指令 + 方向",
      "fontSize": 27,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23504,
      "id": "vm000030",
      "x": 832,
      "y": 225.875,
      "width": 231,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80103,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "Qwen 分词  ·  最多 160",
      "originalText": "Qwen 分词  ·  最多 160",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23505,
      "id": "vm000031",
      "x": 1091,
      "y": 174,
      "width": 2,
      "height": 88,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#AFCBF4",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80104,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23506,
      "id": "vm000032",
      "x": 1118,
      "y": 239,
      "width": 56,
      "height": 7,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#2B5FC1",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80105,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "line",
      "version": 1,
      "versionNonce": 23507,
      "id": "vm000033",
      "x": 1133,
      "y": 237,
      "width": 48,
      "height": 42,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 7,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80106,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          15,
          -26
        ],
        [
          -3,
          -42
        ],
        [
          35,
          -42
        ],
        [
          45,
          -30
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": null,
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23508,
      "id": "vm000034",
      "x": 1127,
      "y": 229,
      "width": 12,
      "height": 12,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 3,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80107,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23509,
      "id": "vm000035",
      "x": 1142,
      "y": 205,
      "width": 12,
      "height": 12,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 3,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80108,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23510,
      "id": "vm000036",
      "x": 1124,
      "y": 189,
      "width": 12,
      "height": 12,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 3,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80109,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23511,
      "id": "vm000037",
      "x": 1162,
      "y": 189,
      "width": 12,
      "height": 12,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 3,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80110,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23512,
      "id": "vm000038",
      "x": 1200,
      "y": 175.125,
      "width": 244,
      "height": 33.75,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80111,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "当前状态 + 短时运动",
      "originalText": "当前状态 + 短时运动",
      "fontSize": 27,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23513,
      "id": "vm000039",
      "x": 1200,
      "y": 225.875,
      "width": 257,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sensors"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80112,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "13 维 + 34 维  ·  最近 0.4 s",
      "originalText": "13 维 + 34 维  ·  最近 0.4 s",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23514,
      "id": "vm000040",
      "x": 1582,
      "y": 150,
      "width": 594,
      "height": 136,
      "angle": 0,
      "strokeColor": "#A4DCD2",
      "backgroundColor": "#E3F6F1",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "wrist"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80113,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000191",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "line",
      "version": 1,
      "versionNonce": 23515,
      "id": "vm000041",
      "x": 1629,
      "y": 189,
      "width": 16,
      "height": 16,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.5,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "wrist"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80114,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          -16,
          0
        ],
        [
          -16,
          16
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": null,
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "line",
      "version": 1,
      "versionNonce": 23516,
      "id": "vm000042",
      "x": 1655,
      "y": 189,
      "width": 16,
      "height": 16,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.5,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "wrist"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80115,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          16,
          0
        ],
        [
          16,
          16
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": null,
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "line",
      "version": 1,
      "versionNonce": 23517,
      "id": "vm000043",
      "x": 1655,
      "y": 247,
      "width": 16,
      "height": 16,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.5,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "wrist"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80116,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          16,
          0
        ],
        [
          16,
          -16
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": null,
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "line",
      "version": 1,
      "versionNonce": 23518,
      "id": "vm000044",
      "x": 1629,
      "y": 247,
      "width": 16,
      "height": 16,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.5,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "wrist"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80117,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          -16,
          0
        ],
        [
          -16,
          -16
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": null,
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23519,
      "id": "vm000045",
      "x": 1625,
      "y": 201,
      "width": 34,
      "height": 34,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1.8,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "wrist"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 4
      },
      "seed": 80118,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "line",
      "version": 1,
      "versionNonce": 23520,
      "id": "vm000046",
      "x": 1627,
      "y": 223,
      "width": 30,
      "height": 11,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "wrist"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80119,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          12,
          -2
        ],
        [
          18,
          -10
        ],
        [
          30,
          -11
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": null,
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23521,
      "id": "vm000047",
      "x": 1701,
      "y": 162.125,
      "width": 349,
      "height": 33.75,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "wrist"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80120,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "腕部原图 ROI  ·  336 × 336",
      "originalText": "腕部原图 ROI  ·  336 × 336",
      "fontSize": 27,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23522,
      "id": "vm000048",
      "x": 1701,
      "y": 208.25,
      "width": 274,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "wrist"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80121,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "固定裁剪 256 × 256 后缩放",
      "originalText": "固定裁剪 256 × 256 后缩放",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23523,
      "id": "vm000049",
      "x": 1701,
      "y": 246.5,
      "width": 250,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "wrist"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80122,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "复用腕部 DINO 和腕部 LoRA",
      "originalText": "复用腕部 DINO 和腕部 LoRA",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23524,
      "id": "vm000050",
      "x": 64,
      "y": 356,
      "width": 436,
      "height": 318,
      "angle": 0,
      "strokeColor": "#A4DCD2",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80123,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000186",
          "type": "arrow"
        },
        {
          "id": "vm000198",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23525,
      "id": "vm000051",
      "x": 88,
      "y": 379,
      "width": 132,
      "height": 36,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#E3F6F1",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 9
      },
      "seed": 80124,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23526,
      "id": "vm000052",
      "x": 110.0,
      "y": 382.25,
      "width": 88,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80125,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "几何路径",
      "originalText": "几何路径",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23527,
      "id": "vm000053",
      "x": 436,
      "y": 382,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80126,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23528,
      "id": "vm000054",
      "x": 445.0,
      "y": 385.125,
      "width": 14,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80127,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "G",
      "originalText": "G",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23529,
      "id": "vm000055",
      "x": 129,
      "y": 453,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80128,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23530,
      "id": "vm000056",
      "x": 145,
      "y": 453,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80129,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23531,
      "id": "vm000057",
      "x": 161,
      "y": 453,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80130,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23532,
      "id": "vm000058",
      "x": 129,
      "y": 469,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80131,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23533,
      "id": "vm000059",
      "x": 145,
      "y": 469,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80132,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23534,
      "id": "vm000060",
      "x": 161,
      "y": 469,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80133,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23535,
      "id": "vm000061",
      "x": 129,
      "y": 485,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80134,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23536,
      "id": "vm000062",
      "x": 145,
      "y": 485,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80135,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23537,
      "id": "vm000063",
      "x": 161,
      "y": 485,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80136,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23538,
      "id": "vm000064",
      "x": 204,
      "y": 453,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80137,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23539,
      "id": "vm000065",
      "x": 220,
      "y": 453,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80138,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23540,
      "id": "vm000066",
      "x": 236,
      "y": 453,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80139,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23541,
      "id": "vm000067",
      "x": 204,
      "y": 469,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80140,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23542,
      "id": "vm000068",
      "x": 220,
      "y": 469,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80141,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23543,
      "id": "vm000069",
      "x": 236,
      "y": 469,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80142,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23544,
      "id": "vm000070",
      "x": 204,
      "y": 485,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80143,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23545,
      "id": "vm000071",
      "x": 220,
      "y": 485,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80144,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23546,
      "id": "vm000072",
      "x": 236,
      "y": 485,
      "width": 13,
      "height": 13,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#A4DCD2",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 2
      },
      "seed": 80145,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23547,
      "id": "vm000073",
      "x": 274,
      "y": 458.375,
      "width": 126,
      "height": 31.25,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80146,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "2 × 256 块",
      "originalText": "2 × 256 块",
      "fontSize": 25,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23548,
      "id": "vm000074",
      "x": 154.5,
      "y": 529.875,
      "width": 255,
      "height": 36.25,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80147,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "DINO 稠密几何编码",
      "originalText": "DINO 稠密几何编码",
      "fontSize": 29,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23549,
      "id": "vm000075",
      "x": 155.5,
      "y": 578.625,
      "width": 253,
      "height": 28.75,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80148,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "二维坐标 + 相机身份编码",
      "originalText": "二维坐标 + 相机身份编码",
      "fontSize": 23,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23550,
      "id": "vm000076",
      "x": 140.0,
      "y": 622.25,
      "width": 284,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geo"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80149,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "512 × 672  ·  保留空间位置",
      "originalText": "512 × 672  ·  保留空间位置",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23551,
      "id": "vm000077",
      "x": 550,
      "y": 356,
      "width": 510,
      "height": 318,
      "angle": 0,
      "strokeColor": "#AFCBF4",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80150,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000187",
          "type": "arrow"
        },
        {
          "id": "vm000188",
          "type": "arrow"
        },
        {
          "id": "vm000199",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23552,
      "id": "vm000078",
      "x": 574,
      "y": 379,
      "width": 132,
      "height": 36,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#EBF3FF",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 9
      },
      "seed": 80151,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23553,
      "id": "vm000079",
      "x": 596.0,
      "y": 382.25,
      "width": 88,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80152,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "语义路径",
      "originalText": "语义路径",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23554,
      "id": "vm000080",
      "x": 723,
      "y": 379,
      "width": 305,
      "height": 36,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#EBF3FF",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 9
      },
      "seed": 80153,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23555,
      "id": "vm000081",
      "x": 762.5,
      "y": 384.125,
      "width": 226,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80154,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "Prismatic 投影前分路处理",
      "originalText": "Prismatic 投影前分路处理",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23556,
      "id": "vm000082",
      "x": 577,
      "y": 437,
      "width": 200,
      "height": 36,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#EBF3FF",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 9
      },
      "seed": 80155,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23557,
      "id": "vm000083",
      "x": 607.5,
      "y": 440.875,
      "width": 139,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80156,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "全局 256 → 64",
      "originalText": "全局 256 → 64",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23558,
      "id": "vm000084",
      "x": 789,
      "y": 437,
      "width": 244,
      "height": 36,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#E3F6F1",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 9
      },
      "seed": 80157,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23559,
      "id": "vm000085",
      "x": 848.0,
      "y": 440.875,
      "width": 126,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80158,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "腕部保留 256",
      "originalText": "腕部保留 256",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23560,
      "id": "vm000086",
      "x": 620.5,
      "y": 494.25,
      "width": 369,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80159,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "320 个视觉 token + 文本 + 状态 + 运动",
      "originalText": "320 个视觉 token + 文本 + 状态 + 运动",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23561,
      "id": "vm000087",
      "x": 805,
      "y": 535,
      "width": 0,
      "height": 27,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80160,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          27
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": null,
      "endBinding": null,
      "elbowed": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23562,
      "id": "vm000088",
      "x": 577,
      "y": 570,
      "width": 456,
      "height": 84,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#EBF3FF",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 10
      },
      "seed": 80161,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23563,
      "id": "vm000089",
      "x": 660.0,
      "y": 577.75,
      "width": 290,
      "height": 32.5,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80162,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "Qwen2.5-0.5B 上下文流",
      "originalText": "Qwen2.5-0.5B 上下文流",
      "fontSize": 26,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23564,
      "id": "vm000090",
      "x": 666.0,
      "y": 618.875,
      "width": 278,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "qwen"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80163,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "前 16 层  ·  宽度 896  ·  冻结",
      "originalText": "前 16 层  ·  宽度 896  ·  冻结",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23565,
      "id": "vm000091",
      "x": 1110,
      "y": 356,
      "width": 450,
      "height": 112,
      "angle": 0,
      "strokeColor": "#CDB9F0",
      "backgroundColor": "#F3EEFD",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "summary"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80164,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000189",
          "type": "arrow"
        },
        {
          "id": "vm000190",
          "type": "arrow"
        },
        {
          "id": "vm000192",
          "type": "arrow"
        },
        {
          "id": "vm000193",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23566,
      "id": "vm000092",
      "x": 1251.0,
      "y": 371.5,
      "width": 168,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "summary"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80165,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "五类观测摘要",
      "originalText": "五类观测摘要",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23567,
      "id": "vm000093",
      "x": 1184.5,
      "y": 416.25,
      "width": 301,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "summary"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80166,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "双路 DINO、语言、状态、运动",
      "originalText": "双路 DINO、语言、状态、运动",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23568,
      "id": "vm000094",
      "x": 1110,
      "y": 520,
      "width": 450,
      "height": 154,
      "angle": 0,
      "strokeColor": "#CDB9F0",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "memory"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80167,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000193",
          "type": "arrow"
        },
        {
          "id": "vm000195",
          "type": "arrow"
        },
        {
          "id": "vm000196",
          "type": "arrow"
        },
        {
          "id": "vm000197",
          "type": "arrow"
        },
        {
          "id": "vm000200",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23569,
      "id": "vm000095",
      "x": 1130,
      "y": 541,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#7045B2",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "memory"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80168,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23570,
      "id": "vm000096",
      "x": 1138.0,
      "y": 544.125,
      "width": 16,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "memory"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80169,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "M",
      "originalText": "M",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23571,
      "id": "vm000097",
      "x": 1261.0,
      "y": 538.5,
      "width": 168,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "memory"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80170,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "门控任务记忆",
      "originalText": "门控任务记忆",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23572,
      "id": "vm000098",
      "x": 1177.5,
      "y": 588.625,
      "width": 315,
      "height": 28.75,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "memory"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80171,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "8 × 256 维记忆  →  256 维读出",
      "originalText": "8 × 256 维记忆  →  256 维读出",
      "fontSize": 23,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23573,
      "id": "vm000099",
      "x": 1240.5,
      "y": 630.875,
      "width": 189,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "memory"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80172,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "每次新决策更新一次",
      "originalText": "每次新决策更新一次",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23574,
      "id": "vm000100",
      "x": 1620,
      "y": 356,
      "width": 556,
      "height": 112,
      "angle": 0,
      "strokeColor": "#A4DCD2",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "local"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80173,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000191",
          "type": "arrow"
        },
        {
          "id": "vm000194",
          "type": "arrow"
        },
        {
          "id": "vm000197",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23575,
      "id": "vm000101",
      "x": 1641,
      "y": 381,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "local"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80174,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23576,
      "id": "vm000102",
      "x": 1650.5,
      "y": 384.125,
      "width": 13,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "local"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80175,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "R",
      "originalText": "R",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23577,
      "id": "vm000103",
      "x": 1722.5,
      "y": 371.5,
      "width": 351,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "local"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80176,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "局部网格  ·  24 × 24 = 576",
      "originalText": "局部网格  ·  24 × 24 = 576",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23578,
      "id": "vm000104",
      "x": 1721.0,
      "y": 416.25,
      "width": 354,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "local"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80177,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "语言与记忆引导 8 × 512 维控制查询",
      "originalText": "语言与记忆引导 8 × 512 维控制查询",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23579,
      "id": "vm000105",
      "x": 1620,
      "y": 520,
      "width": 556,
      "height": 154,
      "angle": 0,
      "strokeColor": "#A4DCD2",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "control"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80178,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000192",
          "type": "arrow"
        },
        {
          "id": "vm000194",
          "type": "arrow"
        },
        {
          "id": "vm000195",
          "type": "arrow"
        },
        {
          "id": "vm000201",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23580,
      "id": "vm000106",
      "x": 1641,
      "y": 541,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "control"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80179,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23581,
      "id": "vm000107",
      "x": 1651.0,
      "y": 544.125,
      "width": 12,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "control"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80180,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "C",
      "originalText": "C",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23582,
      "id": "vm000108",
      "x": 1800.0,
      "y": 537.5,
      "width": 196,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "control"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80181,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "512 维控制特征",
      "originalText": "512 维控制特征",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23583,
      "id": "vm000109",
      "x": 1640,
      "y": 581,
      "width": 125,
      "height": 36,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#EBF3FF",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "control"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 9
      },
      "seed": 80182,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23584,
      "id": "vm000110",
      "x": 1662.5,
      "y": 585.5,
      "width": 80,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "control"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80183,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "观测 128",
      "originalText": "观测 128",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23585,
      "id": "vm000111",
      "x": 1772,
      "y": 581,
      "width": 129,
      "height": 36,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F3EEFD",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "control"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 9
      },
      "seed": 80184,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23586,
      "id": "vm000112",
      "x": 1796.5,
      "y": 585.5,
      "width": 80,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "control"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80185,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "记忆 128",
      "originalText": "记忆 128",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23587,
      "id": "vm000113",
      "x": 1908,
      "y": 581,
      "width": 248,
      "height": 36,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#E3F6F1",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "control"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 9
      },
      "seed": 80186,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23588,
      "id": "vm000114",
      "x": 1972.0,
      "y": 585.5,
      "width": 120,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "control"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80187,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "腕部局部 256",
      "originalText": "腕部局部 256",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23589,
      "id": "vm000115",
      "x": 1739.5,
      "y": 630.875,
      "width": 317,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "control"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80188,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "投影至 672 维，注入所有动作位置",
      "originalText": "投影至 672 维，注入所有动作位置",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23590,
      "id": "vm000116",
      "x": 64,
      "y": 750,
      "width": 1496,
      "height": 422,
      "angle": 0,
      "strokeColor": "#B6CBE3",
      "backgroundColor": "#F2F6FC",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "expertpanel"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 24
      },
      "seed": 80189,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23591,
      "id": "vm000117",
      "x": 109,
      "y": 771.5,
      "width": 196,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "expertpanel"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80190,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "交织式动作专家",
      "originalText": "交织式动作专家",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23592,
      "id": "vm000118",
      "x": 385,
      "y": 777.25,
      "width": 407,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "expertpanel"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80191,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "16 层  ·  宽度 672  ·  SA 与 CA 交替 8 组",
      "originalText": "16 层  ·  宽度 672  ·  SA 与 CA 交替 8 组",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23593,
      "id": "vm000119",
      "x": 103,
      "y": 840,
      "width": 390,
      "height": 119,
      "angle": 0,
      "strokeColor": "#A4DCD2",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geokv"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80192,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000198",
          "type": "arrow"
        },
        {
          "id": "vm000203",
          "type": "arrow"
        },
        {
          "id": "vm000205",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23594,
      "id": "vm000120",
      "x": 120,
      "y": 856,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geokv"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80193,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23595,
      "id": "vm000121",
      "x": 129.0,
      "y": 859.125,
      "width": 14,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geokv"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80194,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "G",
      "originalText": "G",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23596,
      "id": "vm000122",
      "x": 214.0,
      "y": 860.5,
      "width": 168,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geokv"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80195,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "分视角注意力",
      "originalText": "分视角注意力",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23597,
      "id": "vm000123",
      "x": 188.0,
      "y": 905.25,
      "width": 220,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "geokv"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80196,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "全局、腕部各自归一化",
      "originalText": "全局、腕部各自归一化",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23598,
      "id": "vm000124",
      "x": 550,
      "y": 840,
      "width": 510,
      "height": 119,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "#122C45",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sa"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80197,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000199",
          "type": "arrow"
        },
        {
          "id": "vm000202",
          "type": "arrow"
        },
        {
          "id": "vm000203",
          "type": "arrow"
        },
        {
          "id": "vm000204",
          "type": "arrow"
        },
        {
          "id": "vm000206",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23599,
      "id": "vm000125",
      "x": 694.0,
      "y": 859.5,
      "width": 222,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sa"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80198,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "SA   联合自注意力",
      "originalText": "SA   联合自注意力",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23600,
      "id": "vm000126",
      "x": 651.0,
      "y": 909.25,
      "width": 308,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#D6E9F9",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sa"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80199,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "读取上下文、当前及更早的动作",
      "originalText": "读取上下文、当前及更早的动作",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23601,
      "id": "vm000127",
      "x": 1110,
      "y": 840,
      "width": 411,
      "height": 119,
      "angle": 0,
      "strokeColor": "#CDB9F0",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "router"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80200,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000200",
          "type": "arrow"
        },
        {
          "id": "vm000204",
          "type": "arrow"
        },
        {
          "id": "vm000207",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23602,
      "id": "vm000128",
      "x": 1217.0,
      "y": 860.5,
      "width": 196,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "router"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80201,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "逐动作视角路由",
      "originalText": "逐动作视角路由",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23603,
      "id": "vm000129",
      "x": 1194.0,
      "y": 905.25,
      "width": 242,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "router"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80202,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "动作隐状态 + 语言 + 记忆",
      "originalText": "动作隐状态 + 语言 + 记忆",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23604,
      "id": "vm000130",
      "x": 103,
      "y": 1020,
      "width": 1418,
      "height": 114,
      "angle": 0,
      "strokeColor": "#BED1E5",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 14
      },
      "seed": 80203,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000205",
          "type": "arrow"
        },
        {
          "id": "vm000206",
          "type": "arrow"
        },
        {
          "id": "vm000207",
          "type": "arrow"
        },
        {
          "id": "vm000208",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23605,
      "id": "vm000131",
      "x": 103,
      "y": 1020,
      "width": 295,
      "height": 114,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#2B5FC1",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 14
      },
      "seed": 80204,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23606,
      "id": "vm000132",
      "x": 159.5,
      "y": 1040.75,
      "width": 181,
      "height": 32.5,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80205,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "CA   交叉注意力",
      "originalText": "CA   交叉注意力",
      "fontSize": 26,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23607,
      "id": "vm000133",
      "x": 176.5,
      "y": 1087.875,
      "width": 147,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#E0EEFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80206,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "三路相加后投影",
      "originalText": "三路相加后投影",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23608,
      "id": "vm000134",
      "x": 518.0,
      "y": 1040.375,
      "width": 100,
      "height": 31.25,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80207,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "加权几何",
      "originalText": "加权几何",
      "fontSize": 25,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23609,
      "id": "vm000135",
      "x": 463.0,
      "y": 1086.875,
      "width": 210,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80208,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "全局与腕部按权重融合",
      "originalText": "全局与腕部按权重融合",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23610,
      "id": "vm000136",
      "x": 869.0,
      "y": 1040.375,
      "width": 150,
      "height": 31.25,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80209,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "独立任务条件",
      "originalText": "独立任务条件",
      "fontSize": 25,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23611,
      "id": "vm000137",
      "x": 860.0,
      "y": 1086.875,
      "width": 168,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80210,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "文本、状态和运动",
      "originalText": "文本、状态和运动",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23612,
      "id": "vm000138",
      "x": 1277.0,
      "y": 1040.375,
      "width": 100,
      "height": 31.25,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80211,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "局部几何",
      "originalText": "局部几何",
      "fontSize": 25,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23613,
      "id": "vm000139",
      "x": 1221.0,
      "y": 1086.875,
      "width": 212,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80212,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "门控读取 576 个局部块",
      "originalText": "门控读取 576 个局部块",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23614,
      "id": "vm000140",
      "x": 738.0,
      "y": 1055.75,
      "width": 20,
      "height": 42.5,
      "angle": 0,
      "strokeColor": "#62788D",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80213,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "+",
      "originalText": "+",
      "fontSize": 34,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23615,
      "id": "vm000141",
      "x": 1120.0,
      "y": 1055.75,
      "width": 20,
      "height": 42.5,
      "angle": 0,
      "strokeColor": "#62788D",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80214,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "+",
      "originalText": "+",
      "fontSize": 34,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23616,
      "id": "vm000142",
      "x": 1194,
      "y": 1041,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80215,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23617,
      "id": "vm000143",
      "x": 1203.5,
      "y": 1044.125,
      "width": 13,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "ca"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80216,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "R",
      "originalText": "R",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23618,
      "id": "vm000144",
      "x": 1620,
      "y": 750,
      "width": 509,
      "height": 209,
      "angle": 0,
      "strokeColor": "#F2C499",
      "backgroundColor": "#FFF2E4",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "noise"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80217,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000201",
          "type": "arrow"
        },
        {
          "id": "vm000202",
          "type": "arrow"
        },
        {
          "id": "vm000211",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23619,
      "id": "vm000145",
      "x": 1707.5,
      "y": 772.5,
      "width": 333,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#AB4C15",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "noise"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80218,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "流匹配  ·  动作与时间编码",
      "originalText": "流匹配  ·  动作与时间编码",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23620,
      "id": "vm000146",
      "x": 1735.0,
      "y": 836.75,
      "width": 278,
      "height": 32.5,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "noise"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80219,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "带噪动作块 + 去噪时刻 t",
      "originalText": "带噪动作块 + 去噪时刻 t",
      "fontSize": 26,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23621,
      "id": "vm000147",
      "x": 1731.0,
      "y": 883.25,
      "width": 286,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "noise"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80220,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "拼接时间编码，融合控制特征",
      "originalText": "拼接时间编码，融合控制特征",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23622,
      "id": "vm000148",
      "x": 1749.0,
      "y": 920.875,
      "width": 250,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#AB4C15",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "noise"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80221,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "20 个动作 token × 672 维",
      "originalText": "20 个动作 token × 672 维",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23623,
      "id": "vm000149",
      "x": 1620,
      "y": 1020,
      "width": 509,
      "height": 152,
      "angle": 0,
      "strokeColor": "#F2C499",
      "backgroundColor": "#FFF2E4",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "velocity"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80222,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000208",
          "type": "arrow"
        },
        {
          "id": "vm000211",
          "type": "arrow"
        },
        {
          "id": "vm000214",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23624,
      "id": "vm000150",
      "x": 1639,
      "y": 1039,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#AB4C15",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "velocity"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80223,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23625,
      "id": "vm000151",
      "x": 1649.0,
      "y": 1042.125,
      "width": 12,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "velocity"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80224,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "V",
      "originalText": "V",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23626,
      "id": "vm000152",
      "x": 1744.0,
      "y": 1039.75,
      "width": 260,
      "height": 32.5,
      "angle": 0,
      "strokeColor": "#AB4C15",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "velocity"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80225,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "速度场预测与欧拉积分",
      "originalText": "速度场预测与欧拉积分",
      "fontSize": 26,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23627,
      "id": "vm000153",
      "x": 1728.0,
      "y": 1087.25,
      "width": 292,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "velocity"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80226,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "从高斯噪声开始  ·  t 从 1 到 0",
      "originalText": "从高斯噪声开始  ·  t 从 1 到 0",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23628,
      "id": "vm000154",
      "x": 1717.0,
      "y": 1129.25,
      "width": 314,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "velocity"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80227,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "整块更新 10 轮  ·  复用 KV 缓存",
      "originalText": "整块更新 10 轮  ·  复用 KV 缓存",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23629,
      "id": "vm000155",
      "x": 1620,
      "y": 1230,
      "width": 509,
      "height": 119,
      "angle": 0,
      "strokeColor": "#AB4C15",
      "backgroundColor": "#AB4C15",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "chunk"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80228,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000214",
          "type": "arrow"
        },
        {
          "id": "vm000215",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23630,
      "id": "vm000156",
      "x": 1749.0,
      "y": 1247.875,
      "width": 252,
      "height": 36.25,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "chunk"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80229,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "20 × 9  相对动作块",
      "originalText": "20 × 9  相对动作块",
      "fontSize": 29,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23631,
      "id": "vm000157",
      "x": 1733.0,
      "y": 1299.25,
      "width": 284,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#FFF2E4",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "chunk"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80230,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "3 维平移 + 6 维旋转  ·  约 1 s",
      "originalText": "3 维平移 + 6 维旋转  ·  约 1 s",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23632,
      "id": "vm000158",
      "x": 1092,
      "y": 1230,
      "width": 468,
      "height": 119,
      "angle": 0,
      "strokeColor": "#F2C499",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "decode"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80231,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000215",
          "type": "arrow"
        },
        {
          "id": "vm000216",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23633,
      "id": "vm000159",
      "x": 1228.0,
      "y": 1249.5,
      "width": 196,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#AB4C15",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "decode"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80232,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "还原世界系目标",
      "originalText": "还原世界系目标",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23634,
      "id": "vm000160",
      "x": 1170.0,
      "y": 1294.25,
      "width": 312,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "decode"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80233,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "反归一化  ·  共享当前 TCP 锚点",
      "originalText": "反归一化  ·  共享当前 TCP 锚点",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23635,
      "id": "vm000161",
      "x": 560,
      "y": 1230,
      "width": 472,
      "height": 119,
      "angle": 0,
      "strokeColor": "#F2C499",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80234,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000216",
          "type": "arrow"
        },
        {
          "id": "vm000217",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23636,
      "id": "vm000162",
      "x": 725.5,
      "y": 1246.5,
      "width": 141,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80235,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "执行前 8 步",
      "originalText": "执行前 8 步",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23637,
      "id": "vm000163",
      "x": 611.0,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#AB4C15",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80236,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23638,
      "id": "vm000164",
      "x": 629.7,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#AB4C15",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80237,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23639,
      "id": "vm000165",
      "x": 648.4,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#AB4C15",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80238,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23640,
      "id": "vm000166",
      "x": 667.1,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#AB4C15",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80239,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23641,
      "id": "vm000167",
      "x": 685.8,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#AB4C15",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80240,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23642,
      "id": "vm000168",
      "x": 704.5,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#AB4C15",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80241,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23643,
      "id": "vm000169",
      "x": 723.2,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#AB4C15",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80242,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23644,
      "id": "vm000170",
      "x": 741.9,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#AB4C15",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80243,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23645,
      "id": "vm000171",
      "x": 760.6,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F6D6BA",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80244,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23646,
      "id": "vm000172",
      "x": 779.3,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F6D6BA",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80245,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23647,
      "id": "vm000173",
      "x": 798.0,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F6D6BA",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80246,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23648,
      "id": "vm000174",
      "x": 816.7,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F6D6BA",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80247,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23649,
      "id": "vm000175",
      "x": 835.4,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F6D6BA",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80248,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23650,
      "id": "vm000176",
      "x": 854.1,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F6D6BA",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80249,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23651,
      "id": "vm000177",
      "x": 872.8,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F6D6BA",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80250,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23652,
      "id": "vm000178",
      "x": 891.5,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F6D6BA",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80251,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23653,
      "id": "vm000179",
      "x": 910.2,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F6D6BA",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80252,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23654,
      "id": "vm000180",
      "x": 928.9,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F6D6BA",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80253,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23655,
      "id": "vm000181",
      "x": 947.5999999999999,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F6D6BA",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80254,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23656,
      "id": "vm000182",
      "x": 966.3,
      "y": 1303,
      "width": 14,
      "height": 21,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F6D6BA",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "execute"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 3
      },
      "seed": 80255,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23657,
      "id": "vm000183",
      "x": 64,
      "y": 1230,
      "width": 436,
      "height": 119,
      "angle": 0,
      "strokeColor": "#AFCBF4",
      "backgroundColor": "#EBF3FF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "next"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 18
      },
      "seed": 80256,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000217",
          "type": "arrow"
        },
        {
          "id": "vm000272",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23658,
      "id": "vm000184",
      "x": 226.0,
      "y": 1249.5,
      "width": 112,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "next"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80257,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "再次观测",
      "originalText": "再次观测",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23659,
      "id": "vm000185",
      "x": 126.0,
      "y": 1294.25,
      "width": 312,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "next"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80258,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "20 Hz 采样  ·  约 0.4 s 后再决策",
      "originalText": "20 Hz 采样  ·  约 0.4 s 后再决策",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23660,
      "id": "vm000186",
      "x": 282,
      "y": 286,
      "width": 0,
      "height": 70,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80259,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          70
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000014",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.35974,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000050",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.5,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23661,
      "id": "vm000187",
      "x": 608,
      "y": 286,
      "width": 0,
      "height": 70,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80260,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          70
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000014",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.89769,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000077",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.11373,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23662,
      "id": "vm000188",
      "x": 890,
      "y": 286,
      "width": 0,
      "height": 70,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80261,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          70
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000023",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.20202,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000077",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.66667,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23663,
      "id": "vm000189",
      "x": 1446,
      "y": 286,
      "width": 0,
      "height": 70,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80262,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          70
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000023",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.90404,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000091",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.74667,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23664,
      "id": "vm000190",
      "x": 649,
      "y": 286,
      "width": 557,
      "height": 70,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80263,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          35
        ],
        [
          557,
          35
        ],
        [
          557,
          70
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000014",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.96535,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000091",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.21333,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23665,
      "id": "vm000191",
      "x": 1898,
      "y": 286,
      "width": 0,
      "height": 70,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80264,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          70
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000040",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.53199,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000100",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.5,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23666,
      "id": "vm000192",
      "x": 1450,
      "y": 468,
      "width": 258,
      "height": 52,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80265,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          32
        ],
        [
          258,
          32
        ],
        [
          258,
          52
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000091",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.75556,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000105",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.15827,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23667,
      "id": "vm000193",
      "x": 1335,
      "y": 468,
      "width": 0,
      "height": 52,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80266,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          52
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000091",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.5,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000094",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.5,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23668,
      "id": "vm000194",
      "x": 1898,
      "y": 468,
      "width": 0,
      "height": 52,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80267,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          52
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000100",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.5,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000105",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.5,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23669,
      "id": "vm000195",
      "x": 1560,
      "y": 597,
      "width": 60,
      "height": 0,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80268,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          60,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000094",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          1.0,
          0.5
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000105",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.5
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23670,
      "id": "vm000196",
      "x": 1110,
      "y": 631,
      "width": 90,
      "height": 138,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.0,
      "strokeStyle": "dashed",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80269,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          -25,
          0
        ],
        [
          -25,
          -138
        ],
        [
          65,
          -138
        ],
        [
          65,
          -111
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000094",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.72078
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000094",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.14444,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23671,
      "id": "vm000197",
      "x": 1497,
      "y": 520,
      "width": 123,
      "height": 107,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80270,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          -37
        ],
        [
          103,
          -37
        ],
        [
          103,
          -107
        ],
        [
          123,
          -107
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000094",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.86,
          0.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000100",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.50893
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23672,
      "id": "vm000198",
      "x": 282,
      "y": 674,
      "width": 198,
      "height": 225,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80271,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          37
        ],
        [
          -198,
          37
        ],
        [
          -198,
          225
        ],
        [
          -179,
          225
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000050",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.5,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000119",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.4958
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23673,
      "id": "vm000199",
      "x": 915,
      "y": 674,
      "width": 0,
      "height": 166,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80272,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          166
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000077",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.71569,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000124",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.71569,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23674,
      "id": "vm000200",
      "x": 1315,
      "y": 674,
      "width": 0,
      "height": 166,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80273,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          166
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000094",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.45556,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000127",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.49878,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23675,
      "id": "vm000201",
      "x": 1874,
      "y": 674,
      "width": 0,
      "height": 76,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80274,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          76
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000105",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.45683,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000144",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.49902,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23676,
      "id": "vm000202",
      "x": 1620,
      "y": 809,
      "width": 605,
      "height": 31,
      "angle": 0,
      "strokeColor": "#AB4C15",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80275,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          -605,
          0
        ],
        [
          -605,
          31
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000144",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.2823
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000124",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.91176,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23677,
      "id": "vm000203",
      "x": 550,
      "y": 899,
      "width": 57,
      "height": 0,
      "angle": 0,
      "strokeColor": "#465F78",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80276,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          -57,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000124",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.4958
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000119",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          1.0,
          0.4958
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23678,
      "id": "vm000204",
      "x": 1060,
      "y": 899,
      "width": 50,
      "height": 0,
      "angle": 0,
      "strokeColor": "#465F78",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80277,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          50,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000124",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          1.0,
          0.4958
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000127",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.4958
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23679,
      "id": "vm000205",
      "x": 297,
      "y": 959,
      "width": 183,
      "height": 61,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80278,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          27
        ],
        [
          183,
          27
        ],
        [
          183,
          61
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000119",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.49744,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000130",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.26587,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23680,
      "id": "vm000206",
      "x": 925,
      "y": 959,
      "width": 0,
      "height": 61,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80279,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          61
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000124",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.73529,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000130",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.57969,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23681,
      "id": "vm000207",
      "x": 1315,
      "y": 959,
      "width": 654,
      "height": 61,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80280,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          27
        ],
        [
          -654,
          27
        ],
        [
          -654,
          61
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000127",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.49878,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000130",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.39351,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23682,
      "id": "vm000208",
      "x": 1521,
      "y": 1077,
      "width": 99,
      "height": 0,
      "angle": 0,
      "strokeColor": "#AB4C15",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80281,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          99,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000130",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          1.0,
          0.5
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000149",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.375
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23683,
      "id": "vm000209",
      "x": 1054,
      "y": 970,
      "width": 149,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F2F6FC",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "routerWeight"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80282,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23684,
      "id": "vm000210",
      "x": 1078.0,
      "y": 972.5,
      "width": 100,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "routerWeight"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80283,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "双视角权重",
      "originalText": "双视角权重",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23685,
      "id": "vm000211",
      "x": 2129,
      "y": 1101,
      "width": 42,
      "height": 246,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "dashed",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80284,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          42,
          0
        ],
        [
          42,
          -246
        ],
        [
          0,
          -246
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000149",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          1.0,
          0.53289
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000144",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          1.0,
          0.50239
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23686,
      "id": "vm000212",
      "x": 1193,
      "y": 792,
      "width": 104,
      "height": 33,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#F2F6FC",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "noiseNote"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80285,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23687,
      "id": "vm000213",
      "x": 1205.0,
      "y": 794.5,
      "width": 80,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#AB4C15",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "noiseNote"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80286,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "动作输入",
      "originalText": "动作输入",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23688,
      "id": "vm000214",
      "x": 1874,
      "y": 1172,
      "width": 0,
      "height": 58,
      "angle": 0,
      "strokeColor": "#AB4C15",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80287,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          58
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000149",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.49902,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000155",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.49902,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23689,
      "id": "vm000215",
      "x": 1620,
      "y": 1290,
      "width": 60,
      "height": 0,
      "angle": 0,
      "strokeColor": "#AB4C15",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80288,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          -60,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000155",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.5042
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000158",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          1.0,
          0.5042
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23690,
      "id": "vm000216",
      "x": 1092,
      "y": 1290,
      "width": 60,
      "height": 0,
      "angle": 0,
      "strokeColor": "#AB4C15",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80289,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          -60,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000158",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.5042
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000161",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          1.0,
          0.5042
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23691,
      "id": "vm000217",
      "x": 560,
      "y": 1290,
      "width": 60,
      "height": 0,
      "angle": 0,
      "strokeColor": "#AB4C15",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80290,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          -60,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000161",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.5042
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000183",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          1.0,
          0.5042
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23692,
      "id": "vm000218",
      "x": 64,
      "y": 1410,
      "width": 901,
      "height": 288,
      "angle": 0,
      "strokeColor": "#E9B4C9",
      "backgroundColor": "#FDF0F5",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "trainpanel"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 21
      },
      "seed": 80291,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23693,
      "id": "vm000219",
      "x": 91,
      "y": 1436.625,
      "width": 15,
      "height": 28.75,
      "angle": 0,
      "strokeColor": "#AD3963",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "trainpanel"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80292,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "A",
      "originalText": "A",
      "fontSize": 23,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23694,
      "id": "vm000220",
      "x": 137,
      "y": 1433.5,
      "width": 112,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "trainpanel"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80293,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "监督学习",
      "originalText": "监督学习",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23695,
      "id": "vm000221",
      "x": 324,
      "y": 1438.875,
      "width": 449,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#AD3963",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "trainpanel"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80294,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "E5  ·  预热 16 个决策，再对 16 个决策反向传播",
      "originalText": "E5  ·  预热 16 个决策，再对 16 个决策反向传播",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23696,
      "id": "vm000222",
      "x": 90,
      "y": 1500,
      "width": 487,
      "height": 105,
      "angle": 0,
      "strokeColor": "#E9B4C9",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "aux"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 12
      },
      "seed": 80295,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23697,
      "id": "vm000223",
      "x": 105,
      "y": 1514,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#7045B2",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "aux"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80296,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23698,
      "id": "vm000224",
      "x": 113.0,
      "y": 1517.125,
      "width": 16,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "aux"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80297,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "M",
      "originalText": "M",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23699,
      "id": "vm000225",
      "x": 151,
      "y": 1515.625,
      "width": 276,
      "height": 28.75,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "aux"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80298,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "阶段、进度与完成概率预测",
      "originalText": "阶段、进度与完成概率预测",
      "fontSize": 23,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23700,
      "id": "vm000226",
      "x": 112,
      "y": 1561.875,
      "width": 358,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "aux"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80299,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "辅助损失权重依次为 0.10、0.10、0.05",
      "originalText": "辅助损失权重依次为 0.10、0.10、0.05",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23701,
      "id": "vm000227",
      "x": 612,
      "y": 1500,
      "width": 327,
      "height": 105,
      "angle": 0,
      "strokeColor": "#E9B4C9",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "fm"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 12
      },
      "seed": 80300,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23702,
      "id": "vm000228",
      "x": 629,
      "y": 1514,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#AB4C15",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "fm"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80301,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23703,
      "id": "vm000229",
      "x": 639.0,
      "y": 1517.125,
      "width": 12,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "fm"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80302,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "V",
      "originalText": "V",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23704,
      "id": "vm000230",
      "x": 677,
      "y": 1515.0,
      "width": 120,
      "height": 30.0,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "fm"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80303,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "流匹配损失",
      "originalText": "流匹配损失",
      "fontSize": 24,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23705,
      "id": "vm000231",
      "x": 656.0,
      "y": 1562.5,
      "width": 240,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "fm"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80304,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "目标速度 = 噪声 − 专家动作",
      "originalText": "目标速度 = 噪声 − 专家动作",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23706,
      "id": "vm000232",
      "x": 313.0,
      "y": 1636.375,
      "width": 402,
      "height": 31.25,
      "angle": 0,
      "strokeColor": "#AD3963",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "trainpanel"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80305,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "总损失 = 流匹配损失 + 记忆辅助损失",
      "originalText": "总损失 = 流匹配损失 + 记忆辅助损失",
      "fontSize": 25,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23707,
      "id": "vm000233",
      "x": 586.0,
      "y": 1536.125,
      "width": 16,
      "height": 33.75,
      "angle": 0,
      "strokeColor": "#AD3963",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "trainpanel"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80306,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "+",
      "originalText": "+",
      "fontSize": 27,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23708,
      "id": "vm000234",
      "x": 1000,
      "y": 1410,
      "width": 1176,
      "height": 288,
      "angle": 0,
      "strokeColor": "#C5D6E7",
      "backgroundColor": "#EDF3FA",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "rlpanel"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 21
      },
      "seed": 80307,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23709,
      "id": "vm000235",
      "x": 1029,
      "y": 1436.625,
      "width": 16,
      "height": 28.75,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "rlpanel"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80308,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "B",
      "originalText": "B",
      "fontSize": 23,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23710,
      "id": "vm000236",
      "x": 1075,
      "y": 1433.5,
      "width": 280,
      "height": 35.0,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "rlpanel"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80309,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "FlexRLT 仿真强化学习",
      "originalText": "FlexRLT 仿真强化学习",
      "fontSize": 28,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23711,
      "id": "vm000237",
      "x": 1460,
      "y": 1438.875,
      "width": 354,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "rlpanel"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80310,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "冻结基座  ·  仅更新 Actor 与双 Critic",
      "originalText": "冻结基座  ·  仅更新 Actor 与双 Critic",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23712,
      "id": "vm000238",
      "x": 1025,
      "y": 1500,
      "width": 355,
      "height": 134,
      "angle": 0,
      "strokeColor": "#AFCBF4",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "rlinput"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 12
      },
      "seed": 80311,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000252",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23713,
      "id": "vm000239",
      "x": 1044,
      "y": 1519.25,
      "width": 269,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "rlinput"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80312,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "E6   E0 动作展平  ·  180 维",
      "originalText": "E6   E0 动作展平  ·  180 维",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23714,
      "id": "vm000240",
      "x": 1042,
      "y": 1555,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "rlinput"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80313,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23715,
      "id": "vm000241",
      "x": 1052.0,
      "y": 1558.125,
      "width": 12,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "rlinput"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80314,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "C",
      "originalText": "C",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23716,
      "id": "vm000242",
      "x": 1085,
      "y": 1557.875,
      "width": 257,
      "height": 26.25,
      "angle": 0,
      "strokeColor": "#007D79",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "rlinput"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80315,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "E7   E5 控制特征  ·  512 维",
      "originalText": "E7   E5 控制特征  ·  512 维",
      "fontSize": 21,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23717,
      "id": "vm000243",
      "x": 1044,
      "y": 1598.125,
      "width": 285,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "rlinput"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80316,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "另输入状态、方向与 8 步参考动作",
      "originalText": "另输入状态、方向与 8 步参考动作",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23718,
      "id": "vm000244",
      "x": 1425,
      "y": 1500,
      "width": 277,
      "height": 134,
      "angle": 0,
      "strokeColor": "#AFCBF4",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "actor"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 12
      },
      "seed": 80317,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000252",
          "type": "arrow"
        },
        {
          "id": "vm000253",
          "type": "arrow"
        },
        {
          "id": "vm000255",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23719,
      "id": "vm000245",
      "x": 1529.0,
      "y": 1516.75,
      "width": 68,
      "height": 32.5,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "actor"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80318,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "Actor",
      "originalText": "Actor",
      "fontSize": 26,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23720,
      "id": "vm000246",
      "x": 1497.0,
      "y": 1557.25,
      "width": 132,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "actor"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80319,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "修正 8 步动作",
      "originalText": "修正 8 步动作",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23721,
      "id": "vm000247",
      "x": 1477.5,
      "y": 1595.125,
      "width": 171,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "actor"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80320,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "限制与参考块的偏差",
      "originalText": "限制与参考块的偏差",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23722,
      "id": "vm000248",
      "x": 1747,
      "y": 1500,
      "width": 403,
      "height": 58,
      "angle": 0,
      "strokeColor": "#AFCBF4",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sim"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 12
      },
      "seed": 80321,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000253",
          "type": "arrow"
        },
        {
          "id": "vm000254",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23723,
      "id": "vm000249",
      "x": 1828.0,
      "y": 1514.25,
      "width": 240,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#122C45",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "sim"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80322,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "仿真执行  →  奖励与回放",
      "originalText": "仿真执行  →  奖励与回放",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "rectangle",
      "version": 1,
      "versionNonce": 23724,
      "id": "vm000250",
      "x": 1747,
      "y": 1590,
      "width": 403,
      "height": 62,
      "angle": 0,
      "strokeColor": "#E9B4C9",
      "backgroundColor": "#FFFFFF",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "critic"
      ],
      "frameId": null,
      "roundness": {
        "type": 3,
        "value": 12
      },
      "seed": 80323,
      "isDeleted": false,
      "boundElements": [
        {
          "id": "vm000254",
          "type": "arrow"
        },
        {
          "id": "vm000255",
          "type": "arrow"
        }
      ],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23725,
      "id": "vm000251",
      "x": 1837.0,
      "y": 1606.25,
      "width": 222,
      "height": 27.5,
      "angle": 0,
      "strokeColor": "#AD3963",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "critic"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80324,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "双 Critic 估计长期收益",
      "originalText": "双 Critic 估计长期收益",
      "fontSize": 22,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23726,
      "id": "vm000252",
      "x": 1380,
      "y": 1567,
      "width": 45,
      "height": 0,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80325,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          45,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000238",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          1.0,
          0.5
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000244",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.5
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23727,
      "id": "vm000253",
      "x": 1702,
      "y": 1529,
      "width": 45,
      "height": 0,
      "angle": 0,
      "strokeColor": "#2B5FC1",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80326,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          45,
          0
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000244",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          1.0,
          0.21642
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000248",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.5
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23728,
      "id": "vm000254",
      "x": 1948,
      "y": 1558,
      "width": 0,
      "height": 32,
      "angle": 0,
      "strokeColor": "#AD3963",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "dashed",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80327,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          0,
          32
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000248",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.49876,
          1.0
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000250",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.49876,
          0.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23729,
      "id": "vm000255",
      "x": 1747,
      "y": 1621,
      "width": 184,
      "height": 47,
      "angle": 0,
      "strokeColor": "#AD3963",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 3.2,
      "strokeStyle": "dashed",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80328,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          -23,
          0
        ],
        [
          -23,
          47
        ],
        [
          -184,
          47
        ],
        [
          -184,
          13
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000250",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.5
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000244",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.49819,
          1.0
        ],
        "mode": "orbit"
      },
      "elbowed": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23730,
      "id": "vm000256",
      "x": 65,
      "y": 1717.5,
      "width": 220,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#62788D",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80329,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "相同字母表示同一路数据",
      "originalText": "相同字母表示同一路数据",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23731,
      "id": "vm000257",
      "x": 474,
      "y": 1715,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80330,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23732,
      "id": "vm000258",
      "x": 483.0,
      "y": 1718.125,
      "width": 14,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80331,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "G",
      "originalText": "G",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23733,
      "id": "vm000259",
      "x": 520,
      "y": 1717.5,
      "width": 80,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80332,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "双路几何",
      "originalText": "双路几何",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23734,
      "id": "vm000260",
      "x": 760,
      "y": 1715,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#7045B2",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80333,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23735,
      "id": "vm000261",
      "x": 768.0,
      "y": 1718.125,
      "width": 16,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80334,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "M",
      "originalText": "M",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23736,
      "id": "vm000262",
      "x": 806,
      "y": 1717.5,
      "width": 80,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80335,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "任务记忆",
      "originalText": "任务记忆",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23737,
      "id": "vm000263",
      "x": 1046,
      "y": 1715,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80336,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23738,
      "id": "vm000264",
      "x": 1055.5,
      "y": 1718.125,
      "width": 13,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80337,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "R",
      "originalText": "R",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23739,
      "id": "vm000265",
      "x": 1092,
      "y": 1717.5,
      "width": 120,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80338,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "腕部局部特征",
      "originalText": "腕部局部特征",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23740,
      "id": "vm000266",
      "x": 1378,
      "y": 1715,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#007D79",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80339,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23741,
      "id": "vm000267",
      "x": 1388.0,
      "y": 1718.125,
      "width": 12,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80340,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "C",
      "originalText": "C",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23742,
      "id": "vm000268",
      "x": 1424,
      "y": 1717.5,
      "width": 80,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80341,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "控制特征",
      "originalText": "控制特征",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "ellipse",
      "version": 1,
      "versionNonce": 23743,
      "id": "vm000269",
      "x": 1674,
      "y": 1715,
      "width": 32,
      "height": 32,
      "angle": 0,
      "strokeColor": "transparent",
      "backgroundColor": "#AB4C15",
      "fillStyle": "solid",
      "strokeWidth": 2,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80342,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23744,
      "id": "vm000270",
      "x": 1684.0,
      "y": 1718.125,
      "width": 12,
      "height": 23.75,
      "angle": 0,
      "strokeColor": "#FFFFFF",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80343,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "V",
      "originalText": "V",
      "fontSize": 19,
      "fontFamily": 2,
      "textAlign": "center",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "text",
      "version": 1,
      "versionNonce": 23745,
      "id": "vm000271",
      "x": 1720,
      "y": 1717.5,
      "width": 100,
      "height": 25.0,
      "angle": 0,
      "strokeColor": "#435B71",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 1,
      "strokeStyle": "solid",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [
        "legend"
      ],
      "frameId": null,
      "roundness": null,
      "seed": 80344,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "text": "预测速度场",
      "originalText": "预测速度场",
      "fontSize": 20,
      "fontFamily": 2,
      "textAlign": "left",
      "verticalAlign": "middle",
      "lineHeight": 1.25,
      "autoResize": true,
      "containerId": null
    },
    {
      "type": "arrow",
      "version": 1,
      "versionNonce": 23746,
      "id": "vm000272",
      "x": 64,
      "y": 1290,
      "width": 39,
      "height": 1073,
      "angle": 0,
      "strokeColor": "#7045B2",
      "backgroundColor": "transparent",
      "fillStyle": "solid",
      "strokeWidth": 2.7,
      "strokeStyle": "dashed",
      "roughness": 0,
      "opacity": 100,
      "groupIds": [],
      "frameId": null,
      "roundness": null,
      "seed": 80345,
      "isDeleted": false,
      "boundElements": [],
      "updated": 1,
      "link": null,
      "locked": false,
      "points": [
        [
          0,
          0
        ],
        [
          -39,
          0
        ],
        [
          -39,
          -1073
        ],
        [
          0,
          -1073
        ]
      ],
      "lastCommittedPoint": null,
      "startArrowhead": null,
      "endArrowhead": "triangle",
      "startBinding": {
        "elementId": "vm000183",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.5042
        ],
        "mode": "orbit"
      },
      "endBinding": {
        "elementId": "vm000014",
        "focus": 0,
        "gap": 1,
        "fixedPoint": [
          0.0,
          0.49265
        ],
        "mode": "orbit"
      },
      "elbowed": false
    }
  ],
  "appState": {
    "viewBackgroundColor": "#FFFFFF",
    "gridSize": null,
    "scrollX": 0,
    "scrollY": 0,
    "zoom": {
      "value": 0.55
    }
  },
  "files": {}
}
```
%%
