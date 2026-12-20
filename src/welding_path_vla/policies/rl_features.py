"""冻结策略的特征适配点。每次调用只允许执行一次基座前向。"""

from typing import Any


def smolvla_features(policy, batch, *, feature_mode, **rtc):
    """读取 SmolVLA 上下文化后的状态 token，避免额外调用视觉编码器。

    状态位于图像和语言之后。固定长度补齐会改变最后一个 token 的含义，
    因此只支持不额外填充前缀的配置。动作仍由原策略负责采样与 RTC 引导。
    """
    if feature_mode not in {"auto", "prefix_state"} or policy.config.prefix_length:
        raise ValueError("SmolVLA requires prefix_state and prefix_length=0")
    norm = policy.model.vlm_with_expert.get_vlm_model().text_model.norm
    states = []

    def capture(module, inputs, output):
        states.append(output[:, -1].detach().clone())

    handle = norm.register_forward_hook(capture)
    try:
        actions = policy.predict_action_chunk(batch, **rtc)
    finally:
        handle.remove()
    if len(states) != 1:
        raise RuntimeError("Expected one SmolVLA prefix per action chunk")
    return actions, states[0]


# 无原生特征接口的策略按 LeRobot 配置类型注册，训练器不依赖具体模型类。
FEATURE_ADAPTERS = dict.fromkeys(("smolvla", "smolvla_rtc"), smolvla_features)


def predict_with_features(policy: Any, batch: dict, *, feature_mode: str, **rtc):
    """返回同一观测的归一化动作 [B,H,A] 和公开特征 [B,Z]。"""
    native = getattr(policy, "predict_action_chunk_with_features", None)
    if feature_mode == "action_chunk":
        # 显式的通用基线。只能利用完整提案和本体，不能冒充视觉语言隐状态。
        actions = policy.predict_action_chunk(batch, **rtc)
        features = actions.flatten(1)
    elif callable(native):
        mode = "query_mean" if feature_mode == "auto" else feature_mode
        actions, features = native(batch, feature_mode=mode, **rtc)
    else:
        key = getattr(getattr(policy, "config", None), "type", None)
        adapter = FEATURE_ADAPTERS.get(key)
        if adapter is None:
            raise ValueError(
                f"{type(policy).__name__} requires a predict_action_chunk_with_features adapter"
            )
        actions, features = adapter(policy, batch, feature_mode=feature_mode, **rtc)
    if actions.ndim != 3 or features.ndim != 2 or len(actions) != len(features):
        raise ValueError("Expected aligned [B,H,A] actions and [B,Z] features")
    return actions, features
