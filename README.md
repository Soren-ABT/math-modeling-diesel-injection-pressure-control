# 高压油管的压力控制

2019 年全国大学生数学建模竞赛 A 题。[论文](Paper.md) · [赛题评述](Review.md)

## 题目

高压油泵从 A 端向油管供油，喷油器从 B 端间歇喷油。建立燃油质量、密度和压力随时间变化的模型，设计供油及喷油控制策略。

1. 油管内长 500 mm、内径 10 mm，入口 A 处孔径 1.4 mm。泵侧压力保持 160 MPa，管内初始压力为 100 MPa。供油单向阀每次开启后关闭 10 ms。喷油器每秒工作 10 次，每次喷油持续 2.4 ms，前 0.2 ms 线性升至 20 mm³/ms，随后保持至 2.2 ms，最后 0.2 ms 线性降至零。确定使压力稳定在 100 MPa 附近的开启时长，按 10 ms 间隔输出 0 到 20,000 ms 的压力。另设计分别在约 2 s、5 s、10 s 后稳定于 150 MPa 的控制策略。
2. 以凸轮和柱塞腔替代恒压泵，以针阀升程决定出油流量。柱塞腔内径 5 mm，上止点残余容积 20 mm³，下止点由 0.5 MPa 的低压油充满。针阀直径 2.5 mm，锥形密封座半角 9°，喷孔直径 1.4 mm。其余条件沿用第一问，求将压力维持在 100 MPa 附近的凸轮角速度。
3. 增加一个喷油规律相同的喷嘴，求双喷嘴条件下的供油与喷油方案。进一步在 D 处设置直径 1.4 mm 的单向减压出口，给出高压油泵与减压阀的控制策略。

100 MPa 时的燃油密度取 0.850 mg/mm³，压力与密度满足 $dP=(E/\rho)d\rho$。孔口体积流率为 $Q=CA\sqrt{2\Delta P/\rho}$，其中 $C=0.85$，$\rho$ 取高压侧密度。

## 数据

| 附件 | 内容 | 单位 |
| --- | --- | --- |
| [凸轮边缘曲线](Data/附件1-凸轮边缘曲线.xlsx) | 极角、极径 | rad、mm |
| [针阀运动曲线](Data/附件2-针阀运动曲线.xlsx) | 周期内的采样时间与针阀位移 | ms、mm |
| [弹性模量与压力](Data/附件3-弹性模量与压力.xlsx) | 压力与对应弹性模量 | MPa |

数据表由赛题附件的数值重建。[赛题发布页](https://www.mcm.edu.cn/html_cn/node/b0ae8510b9ec0cc0deb2266d2de19ecb.html)

第一问提交时的压力序列见 [求解结果](Results/q1-pressure-series.xlsx)。

## 运行

在仓库根目录使用 Python 3.10 或 3.11。

~~~bash
python -m pip install -r Code/requirements.txt
python Code/q1.py
python Code/q2.py
python Code/q3.py
~~~

三问可分别运行。压力序列表写入 `outputs/q1/`、`outputs/q2/` 和 `outputs/q3/`。第二、三问首次运行需生成凸轮和针阀的数值查找表。

## 贡献者

[@Soren-ABT](https://github.com/Soren-ABT)

## 许可

本仓库的原创内容采用 [GNU Affero General Public License v3.0](LICENSE)（`AGPL-3.0-only`）。题目材料、题给数据、评述及其他第三方材料的使用条件以各自来源为准。
