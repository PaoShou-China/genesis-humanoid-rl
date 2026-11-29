# 模型精度与精简奖励

当前从“环境接口成立”进入“模型和奖励需要逐项验收”的阶段。模型复杂不等于模型准确；没有辨识数据时，只能验证方程、数值行为和软件接口，不能宣称已经得到高保真G1数字模型。

## 奖励：一个目标、两个小代价、一个失败事件

`reward_profile: minimal` 完全替换旧奖励列表，不再叠加alive、姿态、残差L2、残差变化率等重复项。

\[
r_t=\Delta t\left(r_{task}-0.01c_{effort}-0.002c_{slew}\right)-\mathbf1_{failure}.
\]

- `task_target`：站立用归一化倾角/漂移；速度任务用平面/偏航速度误差；朝向用 `(1+cos(error))/2`；航点/推物体用按目标距离归一化的距离核；蹲起用高度范围归一化；触达/关节模仿用物理误差核。都在0–1范围。
- 起身将高度不足和倾角分别无量纲化后组合，保留可学习的稠密信号，不再直接相加米与弧度。
- 跳跃的落地阶段只在经历了任务定义的有效双脚离地事件、且重新有脚接触后获得目标奖励，避免一直站立刷落地阶段回报。
- `effort_cost`：实际电机控制力矩除以对应关节额定力矩的平方均值；不使用策略输出或未限幅PD代理代替实际力矩。
- `slew_cost`：实际处理后目标变化率除以10rad/s的平方均值；10rad/s只是奖励归一化尺度，不是硬件速度上限。采用物理时间单位，策略周期改变时仍可比较。
- `failure_event`：只在物理失败时扣1，超时不扣；函数内部除以控制周期，抵消上游reward manager的dt积分，避免改变控制频率就改变失败惩罚。

以上权重是小幅开发默认值，不是已证明最优。默认H5–H14使用minimal；H1–H4的历史配置保留，可用 `--reward-profile minimal` 或 `h1_minimal.yaml` 显式切换。残差模式下不重复添加残差L2/变化率成本，避免同一动作被多次惩罚。

`ghrl fidelity_audit` 实际激励关节目标，读取reward manager每项加权rate，验证 `sum(rate)*dt` 等于环境返回reward；同时执行两轮PPO（可选）。非有限奖励直接报错，不依赖上游将NaN默默替换成零。

“最有效”仍需用相同物理条件、网络、预算与独立训练seed比较目标项单独使用、加入力矩成本、再加入slew成本；评价成功/恢复能力、能耗与饱和，不用训练回报证明自己的奖励最优。本轮提供的是方向检查、反例与真实接口验收，不是这项统计结论。

## BAM：摩擦预算与电气状态

依据 [Duclusaud等，ICRA2025](https://arxiv.org/abs/2410.08650) 和 [BAM理论文档](https://bam.readthedocs.io/en/latest/theory/models.html) 独立实现方程，没有把其他型号的标定参数当成G1参数。

`humanoid/bam.py` 提供M1–M6摩擦预算函数。在线Genesis/MuJoCo目前只启用M1/M2：

\[
F_1=K_c+K_v|\dot q|,\quad
F_2=K_c+K_v|\dot q|+K_{cs}e^{-(|\dot q|/v_s)^\alpha}.
\]

预算是约束所能提供的最大阻力，不是直接施加的带符号力矩。Genesis每个外部物理步更新native `dofs_frictionloss`，MuJoCo更新同名摩擦约束；由求解器在预算内提供停止力矩。没有用 `sign(0)=0` 或tanh近似冒充零速度静摩擦，也没有再额外减去一次同样的摩擦。

M3–M6使用有符号外载荷；耦合关节接触下不能凭空取零或拿命令力矩当外载荷。它们的独立函数可用于有已知载荷的台架分析，在线适配器显式拒绝，待可靠载荷估计接入后再启用。

电气部分是明确声明的理想内电流控制器加RL电路，不是对G1固件的复现：

\[
i_d=clip(\tau_{PD}/k_t,\pm i_{max}),\quad
a=e^{-R\Delta t/L},\quad
v_d=k_e\dot q+R(i_d-ai)/(1-a),
\]
\[
v=clip(v_d,\pm V_{bus}),\qquad
i^+=ai+(1-a)(v-k_e\dot q)/R,\qquad \tau_m=k_t i^+.
\]

电流还受理想限流保护和原始关节力矩上限限制。电机参数用输出关节侧有效kt/ke，电阻和电感仍为绕组单位；传动比应反映在有效常数中。原模型已包含armature，本模块不再添加一次转子惯量。

所有执行器组共用每机器人母线，以前一物理步正电功率估计负载电流、计算压降；同一物理tick冻结电压，避免组遍历顺序影响结果。记录电流、母线电压、正输入电功率、铜耗、力矩/饱和。电功率是离散近似遥测，不是已标定的整机电池能耗。

当前不含已辨识固件带宽、PWM开关损耗、热降额、再生过压、电池SOC、传动间隙或柔性传动。不能将理想内电流环当成实际电流环带宽测量。

## 参数与校准状态

`configs/actuators/bam_illustrative.yaml` **全部为机制测试示例值**。`allow_unidentified: true` 才允许使用，未提供任何“已校准G1”预设。参数文件有schema、状态、来源与内容哈希；声明identified需要辨识证据元数据，但该声明本身不构成精度证明。

参数可按不重叠的关节正则分组；要求每关节恰好匹配一次。这样才能分别描述髋、膝、踝、上肢电机，不能长期用一个通用参数组代表整机。真实辨识应覆盖：

| 层次 | 所需记录/试验 | 独立验证 |
|---|---|---|
| 电气与内环 | 时间戳、电压、电流、目标/实际q/dq，多频率激励 | 留出整段轨迹的电流/力矩与相位误差 |
| 摩擦 | 已知惯量/载荷的低速、反向、驱动/反驱试验 | 多载荷、双方向；不能只拟合一个正弦 |
| 延迟 | 命令发送、到达、传感采样时刻 | 端到端延迟分布、抖动与丢包 |
| 机器人本体 | 质量、惯量、CoM、传动与连接参数 | 重力补偿、自由摆动和闭环误差 |
| 接触 | 足底几何、摩擦、落地/滑动记录 | 摩擦与柔顺参数和步长收敛分别检查 |

没有这些数据时使用BAM只能提供更完整的模型结构与压力测试，不能保证更贴近真实G1。

## 传感、接触与数值验证

`sensing.proprio_delay_steps` 按**策略周期**计数，使用上游延迟buffer；`history_length` 提供term-major历史堆叠。只延迟本体传感项，内部指令与任务目标不在此统一延迟。高度/目标感知等额外观测仍需各自的测量模型；不声称完整传感链已校准。BAM的电流/母线状态只加到critic，不给actor真值。

`contact` 可配置机器人/平地摩擦、约束时间常数、求解迭代和容差。复杂地形上的ground material override、MuJoCo同语义contact映射尚未实现，明确拒绝而非忽略。现有碰撞几何仍以原MJCF简化几何为准，没有新增足垫柔性。

数值细化应固定策略周期与执行器更新周期，先增加 `timing.substeps`；同时改变外部物理步会改变执行器控制采样，不能把变化全部归因于求解精度。跨引擎一致也不能替代真实数据验证。

## 使用

```bash
# 老任务显式使用精简奖励
ghrl train --task H1 --reward-profile minimal --method residual \
  --iterations 100 --num-envs 8 --device cpu --output outputs/minimal_residual

# BAM示例参数：模型机制验收，绝非真机参数
ghrl fidelity_audit --task H1 --task-config configs/tasks/h1_bam_diagnostic.yaml \
  --steps 32 --ppo --output outputs/bam_audit

# 接触参数、0–1策略步本体延迟、3帧历史，actor288/critic139
ghrl fidelity_audit --task H1 --task-config configs/tasks/h1_bam_sensing_diagnostic.yaml \
  --steps 8 --ppo --output outputs/bam_sensing

# 新任务默认使用精简奖励，实际记录各项贡献
ghrl fidelity_audit --task H10 --steps 8 --ppo --output outputs/getup_reward

# 同一电气/摩擦方程用于MuJoCo独立物理步进
ghrl sim2sim --task-config configs/tasks/h1_bam_diagnostic.yaml \
  --episodes 2 --output outputs/bam_mujoco
```

含传感历史/延迟的raw actor尚无便携观测buffer适配器，导出会禁用旧平地控制契约。无sensing的BAM平地配置支持契约与MuJoCo，同步校验参数文件哈希；外部参数文件需与部署包一起保留。
