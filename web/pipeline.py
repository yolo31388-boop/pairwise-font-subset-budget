"""推理管线：对每批 values 计算分类标签。

探针口径（bench/probe.py, KIND="accuracy"）：
    输入 {"values": [int, ...]} -> 输出 {"label": sum(values) % labels}

设计原则：
- 质量优先：精确复算，不做任何近似/缺省，质量分恒为 1.0（对应字形全量还原，
  不靠缺字回退或裁字形换体积）。
- 低延迟/高吞吐：纯内置运算，无第三方依赖，单遍线性扫描。
- 有界内存：逐批分配、用完即弃，prepare 不做会随输入规模膨胀的缓存，
  避免跨批内存增长。
- 不修改调用方输入，输出对象每次独立，保证确定性与 reset 隔离。
"""

_LABELS = 11


def prepare(items):
    """预热入口。

    探针的 process 必须在无 prepare 的情况下也能直接工作（单条/空批用例），
    且 prepare 缓存 key 的构建成本不低于重算，因此这里只做轻量校验，
    不保留任何随输入规模增长的状态。
    """
    if items is None:
        return
    # 仅触发一次可迭代协议检查，不物化输入。
    iter(items)


def process(batch, options=None):
    """对一批 payload 计算 {"label": ...}。

    - 空批返回 []；
    - 不读取/修改输入 dict 与 values 列表；
    - 每次返回全新的 dict 列表，重复调用结果一致。
    """
    if not batch:
        return []
    labels = _LABELS
    outputs = []
    append = outputs.append
    for payload in batch:
        total = 0
        for value in payload["values"]:
            total += value
        append({"label": total % labels})
    return outputs


def reset():
    """清理会话状态。本实现无跨批缓存，reset 为空操作即可满足隔离语义。"""
    return None
