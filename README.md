# pairwise-klotski-slide

## 领域

游戏、图形与多媒体

## 主题

华容道的连续落位与格位占用

## 说明

落位按连续扫掠、占用按格位掩码、撤销按不可变快照。

初始状态下 `game/klotski.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
