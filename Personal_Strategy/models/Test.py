# -*- coding: utf-8 -*-
import qlib
from qlib.data import D
import os
# 初始化 Qlib
qlib.init(provider_uri=os.path.join("..", "..", "qlib_data", "cn_data"))

# 随便选一个交易日，比如 2025-09-19
date_str = "2025-09-19"

print(f"测试获取 {date_str} 当天的 CSI800 成分股...")

try:
    ins = D.instruments("csi800", start_time=date_str, end_time=date_str)
    ins = ins.tolist() if hasattr(ins, "tolist") else ins
    print(f"✅ 支持按日期过滤, 成分股数量={len(ins)}")
    print("样例:", ins[:10])
except TypeError as e:
    print("❌ 当前 Qlib 版本不支持按日期获取成分股")
    print("报错信息:", str(e))
    print("只能退化为: D.instruments('csi800') (历史全集)")
