# FCJ-Problem

[阅读完整原始题面](PROBLEM.md)

在三个整数寄存器和 100 行伪汇编的限制下，对随机排列的 1 至 99 逐项开平方，分别输出个位与截断后的十分位。寄存器范围为 −1727 至 1727。正式成绩按整轮读取的指令行数计算，越少越好。

**按题面计分，当前最好成绩为整轮期望 113924/99 ≈ 1150.7475 行。** 本轮把每项执行相同指令的直线循环缩至 [19 行](rational19.fcj)，把允许循环次数变化的双寄存器程序缩至 [16 行](compact16.fcj)。另有一份[等时判定树](uniform13.fcj)，每项都读 13 行。

## 算法成绩

### 优先减少整轮读行数

| 程序 | 源码行数 | 整轮读行数 | 方法 |
|---|---:|---:|---|
| [adaptive.fcj](adaptive.fcj) | 100 | 期望 **1150.7475** | 上一项决定下一项进入哪棵判定树 |
| [fused.fcj](fused.fcj) | 100 | 期望 **1150.7475** | 乘法结果同时用于判定和输出 |
| [fixed.fcj](fixed.fcj) | 98 | 固定 **1155** | 单棵判定树，每个排列的总开销相同 |
| [uniform13.fcj](uniform13.fcj) | 67 | 固定 **1287** | 每一项恰好读 13 行，允许不同执行路径 |

期望按 1–99 的均匀随机排列精确计算。自适应版单轮可能读 1080 至 1222 行。需要保证每轮都低于 1157 行时，可选固定开销版。

### 优先缩短程序

| 程序 | 源码行数 | 每项读行数 | 整轮读行数 | 寄存器绝对值峰值 | 方法说明 |
|---|---:|---:|---:|---:|---|
| [rational19.fcj](rational19.fcj) | **19** | **19** | **1881** | 1491 | [联合选参并复用偏移量](docs/joint-search.md#19-行直线循环) |
| [compact16.fcj](compact16.fcj) | **16** | 16–48 | **2688** | 1491 | [双寄存器倒序循环](docs/joint-search.md#16-行双寄存器循环) |
| [rational.fcj](rational.fcj) | 21 | 21 | 2079 | 1278 | [统一倒数法](docs/short-programs.md#统一倒数法) |
| [newton21.fcj](newton21.fcj) | 21 | 21 | 2079 | 1332 | [牛顿法复用平方](docs/short-programs.md#牛顿法复用平方) |
| [compact17.fcj](compact17.fcj) | 17 | 17–49 | 2787 | 1278 | [双寄存器倒序搜索](docs/short-programs.md#双寄存器倒序搜索) |

直线循环从 [22 行](direct.fcj) 缩到 21 行，再降到 19 行。倒序版从 [18 行](compact.fcj) 缩到 17 行，再降到 16 行。两份新程序都直接保留 $x+3-k^2$，整轮分别比上版少读 198 行和 99 行。

**放开源码上限**时，[完整展开版](examples/batch18.fcj)将 99 个计算主体首尾相接，每项只读 18 行。它的源码和整轮开销都是 1782 行，最后自然结束。可用[生成器](batch18.py)从 19 行循环重新生成。

[下界分析](docs/lower-bounds.md)给出独立直线循环的 12–19 行区间，以及任意合法程序的 9–16 行源码区间。固定本轮的前半段后，计算十分位至少还需要 5 条算术指令。两个源码纪录都尚未证明全局最优。

## 研究记录

- **本轮** · [联合搜索与偏移量复用](docs/joint-search.md) 从 72 组整数位参数与 [238 组十分位分式](docs/affine-tails.md)中筛得 6 组联合解。另有[直线程序的下界](docs/last-pair.md)和[任意控制流的下界](docs/source-bound.md)。
- [保留旧除数还是保留整数位](docs/reusing-divisor.md) 用 432 个整数矩阵检验直接复用旧除数的方案。保留平方项时共有 267 组精确分式，在文中的指令顺序下仍需 19 行。
- [有理式参数的反推与定长开方](有理式开方.md) 推导分段常数，解释 3 和 36 的特判。旧版[参数搜索](rational_search.py)在其限定的参数族内找到了 86 组整数位参数和唯一一组十分位参数。
- [三种短程序的执行示例](docs/short-programs.md) 用 35 和 36 对照寄存器变化、行数和取整规则。
- [第七阶段](第七阶段.md) 记录跨输入状态、算术与判定复用，以及两种短程序的初版。
- [第五、六阶段](第五六阶段.md) 记录区间搜索、判定树布局和随机排列的精确计分。
- [题评与基础解法](题评与解法.md) 介绍题目约束和早期构造。[通用下界证明](全局下界.md) 讨论任意合法程序的期望开销。

## 复验

[逐项验证表](verification/cases.csv)列出 99 个输入的 X、Y 真值，以及三个新循环各自的读行数和寄存器绝对值峰值。[下界枚举记录](verification/bounds.txt)给出 15 项检查的完整输出。每项检查的适用范围见[下界分析](docs/lower-bounds.md)。

以下命令在仓库根目录运行，只依赖 Python 标准库，已在 Python 3.13 上验证。请保留断言检查。

```sh
python verify.py
python stage7_verify.py
python batch18.py
python short_bound.py
python affine_search.py
python quadratic_search.py
```

重做有理式搜索和运行完整测试只需额外安装 NumPy。若要重新运行旧版[自适应判定树生成器](adaptive.py)，还需安装 SciPy。

```sh
python -m pip install numpy
python rational_search.py
python joint_search.py
python reuse_bound.py
python uniform_bound.py
python -m unittest -v
```

[回归测试](test_sqrt.py)按整数平方根核对全部联合参数的输出，分别验证三个新循环的 9702 个有序相邻输入对，并检查逐项验证表和展开版源码。独立的 [C++17 下界枚举器](proofs/instruction_bound.cpp)可按[复验说明](docs/lower-bounds.md#五运行证据)编译运行。
