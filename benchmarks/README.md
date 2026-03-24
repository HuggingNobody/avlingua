# 基准测试

`bench_projectors.py` 比较三种投影器在不同输入长度下的单次前向耗时。

```bash
python benchmarks/bench_projectors.py
```

要点：

- **linear / mlp** 逐 token 投影，输出长度等于输入帧数，长视频下 token 数会膨胀。
- **qformer** 输出长度固定为查询数（默认 32），对长序列更友好，但单步计算量更大。

这些数字只用于相对比较，具体取值取决于机器与 NumPy 后端。
