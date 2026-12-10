# Task 4 实施计划：神经网络设计的 PRNG 到底好不好

Task 4 负责人：Hanna Zhang、Jiayi Hao。所有代码和输出只放在 `task4/` 里，不改其他 task 的文件。

> **Implementation update.** The hypotheses below preserve the original plan. See [actual results and protocol changes](README.md). We dropped the direct adversary comparison because the targets and losses differ. Neither MLP recovered RANDU's recurrence in this experiment. The analytical rule succeeded. We expanded evaluation to ten held-out seeds.

本文件把原计划的 5 个步骤细化成可以直接执行的清单，并说明 Task 4 怎么和 Task 1–3 接上。

---

## 0. 这一部分要证明什么

项目主线是"随机性只能被检验推翻，不能被证明"。Task 4 把这个论点用在一个 AI 设计的生成器上。预期结论分三层：

1. **AI 设计的生成器能通过一部分检验，但没有任何可证明的性质，而且能被更强、或更有针对性的检验推翻。** 实际用处很小。（证据：步骤 1–4）
2. **真正的影响是反方向的。** 深度学习要在 GPU 上并行、可复现地生成随机数，因此大规模采用了计数器式生成器（Philox、Threefry）。（证据：步骤 5）
3. **AI 更适合当检验者，不适合当生成器。** （证据：步骤 3b）

原计划里单列的"反方向的影响"一项，细化后并入步骤 5，理由见 §3。

---

## 1. 沿用的约定（和 Task 2、Task 3 保持一致）

| 项目 | 约定 | 来源 |
|---|---|---|
| 生成器接口 | `gen(seed, n) -> np.ndarray`，n 个 [0, 1) 内的浮点数 | README |
| 32 位整数接口 | `gen_u32(seed, n) -> np.ndarray[uint32]`；`gen = gen_u32 / 2**32` | 新增，步骤 4 用 |
| 检验 | Task 3 的 `TESTS`（7 个）和 `evaluate_once`、`evaluate_twice`，参数一个都不改 | Task 3 §2 |
| 单次比较 | seed 1235，n = 10,241 | Task 3 §6 |
| 两层检验 | seed 2027，100 块，每块 10,241 个数 | Task 3 §7 |
| 显著性水平 | α = 0.05 | Task 3 §1 |
| 输出 | `task4/table/task4_*.csv`；`task4/figure/task4_*.png` 和 `.pdf`；都由 notebook 自己写出 | README |
| 幻灯片用图 | Arial 16 pt，无标题，figsize 约 7.6 × 4.6 | `ppt/AI_style_guide.md` §5 |

**有两处和原计划不同。**

- **α 是 0.05，不是 0.01。** "真随机源本身也会有大约 1% 的检验失败"这个数来自 NIST SP 800-22 的 α = 0.01，De Bernardi 等人用的就是它。我们用的是 Task 3 的测试台，α = 0.05，所以理想生成器约有 **5%** 的 p 值小于 0.05。下面所有"相对差异"都以 5% 为基准。
- **输出必须是 32 位精度。** 论文的生成器每个输出是一个 16 位整数 w。如果直接把 u = w / 2¹⁶ 送进 Task 3，会出现两种和随机性无关的拒绝：
  - birthday spacings 把 u 映到 2²⁵ 个"日子"上，而 16 位的 u 只能落在其中 2¹⁶ 个上。间距大量重复，必然被拒绝。
  - runs 检验遇到相邻两个数相等就返回 p = 0。16 位精度下，每块 10,241 个数平均有 10,240 / 2¹⁶ ≈ 0.16 对相邻相等，所以约 15% 的块会得到 p = 0。

  这两种拒绝都是分辨率不够造成的假象（Task 1 的 4 位平方取中法也有同样的问题）。所以每两个 16 位输出拼成一个 32 位整数：`u32 = hi · 2¹⁶ + lo`，再除以 2³²。步骤 4 测速度用的也正好是 32 位整数。

---

## 2. 复现对象：De Bernardi, Khouzani & Malacaria (2018)

下表已对照 arXiv:1810.00378 原文核对。

| | 论文 | 我们的缩小版 |
|---|---|---|
| 生成器 | 输入 (s, o)：16 位种子 s，计数器 o。4 个全连接隐藏层，每层 30 个单元，leaky ReLU。输出层 8 个值，用 "mod" 激活，取值在 [0, 2¹⁶ − 1] | 结构相同。论文没给 mod 的公式，我们取 y = z mod 1，输出字为 floor(2¹⁶·y)，是 uint16。这等于对 2¹⁶·z 取 mod 2¹⁶，常数倍数被最后一层吸收。输入和论文一样是原始整数 (s, o)：试跑时把输入归一化到 [0, 1)，训练就坍缩了 |
| 对手（预测式） | 看 8 个输出中的前 7 个，预测第 8 个。4 层卷积（4 个滤波器，kernel 2，stride 1），接 max pooling，再接 4 个和 1 个单元的全连接层。L1 损失 | 结构相同 |
| 训练 | Adam，lr 0.02，batch 2048，200,000 次迭代；每个 mini-batch 上对手更新 3 次，生成器更新 1 次 | 设置相同，但只训练 30,000 次（另有 2 小时的上限）：试跑时所有健康指标在 2,000 次以内就稳定了，之后只是波动。M1 上约 9 分钟 |
| 生成长序列 | 固定种子，o = 0, 1, 2, … | 相同。训练时 o 取自 [0, 2²⁰)，最多能生成 4 × 2²⁰ = 4,194,304 个 32 位数 |
| 评估 | NIST SP 800-22，188 个检验，α = 0.01，**只用了一个种子**；训练后约 98% 的检验通过 | Task 3 的测试台，α = 0.05，多个种子 |

论文自己承认的局限有四条：只用了一个种子；不做密码学分析；超参数没有系统地搜索；判别式训练偶尔不稳定。我们的步骤 2（多种子）和步骤 3（更强的检验）正好针对前两条。

**步骤 3 的出发点。** 对手只看同一个计数器 o 产生的 8 个数，从来不看相邻计数器 o 和 o + 1 的输出之间有什么关系。而 leaky ReLU 网络是输入的分段线性函数：固定种子后，只要 o、o + 1、o + 2 落在同一个线性区间里，每个输出在 mod 之前都满足 z_j(o) = a_j·o + b_j，所以二阶差分 z_j(o+2) − 2z_j(o+1) + z_j(o) = 0。训练目标完全不惩罚这种跨计数器的结构。这和 RANDU 是同一种情况：一维检验看不出来，沿一个特定方向一看就有结构。

---

## 3. 优先级和时间表

原安排是先做 1、2、4，再做 3、5。建议调整为：

| 顺序 | 步骤 | 时间 | 理由 |
|---|---|---|---|
| 1 | 步骤 1：GAN 生成器 | 3 h | 后面所有步骤都依赖它 |
| 2 | 步骤 2：测试台（先做 Run A，再做 Run B） | 1.5 h | 直接复用 Task 3，产出 slide 的主表 |
| 3 | 步骤 3a：结构检验 | 0.5 h | **唯一直接对应项目主线的结果**；代码很少，照着 Task 3 的 triplet 检验改 |
| 4 | 步骤 4：速度对比 | 0.75 h | slide 3 的标题里就有；用 timeit 就够 |
| 5 | 步骤 3b：更强的预测网络 | 1 h | 加强结论 3；需要再训练一个网络 |
| 并行 | 步骤 5：时间线和反方向的影响 | 1.25 h | 纯写作，不依赖代码。**在步骤 1 训练的时候写**，或者由另一位组员同时写 |

调整的理由：

1. **步骤 3 不能放到最后。** 没有它，Task 4 只是一个跑分结果："GAN 通过了 X% 的检验"。有了它，Task 4 才是项目主线的第四个例子：通过了标准检验，却被一个从结构推出来的检验推翻。这和 Task 2、Task 3 里 RANDU 的故事是同一个结构。3a 只要半小时，应该放在第一梯队。
2. **步骤 5 不是"其次"。** deck 给 Task 4 预留了 4 页，其中 2 页（"文献里的神经网络生成器"和"为什么主流生成器仍然是人工设计的"）主要靠步骤 5 的内容。它不依赖任何代码，最适合放在训练等待的时间里做。
3. **结论 2 需要支撑。** 原计划的第 6 项（GPU 并行导致计数器式生成器被广泛采用）在细化后的列表里没有了，但预期结论 2 还在。要么删掉结论 2，要么把第 6 项并进步骤 5：时间线加一列"主要使用者"，再写一段话，大约 15 分钟。建议后者，因为步骤 4 和 slide 3 都拿 Philox 做对比，听众需要知道为什么选 Philox。

---

## 4. 各步骤细节

### 步骤 1：GAN 生成器（约 3 h）

**环境。** 本机现有的 Python 环境都没有装 PyTorch。训练在 Colab 上做（Colab 自带 torch），或者在本地 `pip install torch`。训练以外的部分（步骤 2、3a、4）只用 NumPy 读取保存好的权重，在任何环境里都能跑。

1.1 **设定。** `torch.set_default_dtype(torch.float64)`：z 可以大到 10⁵–10⁸，z mod 1 取决于每次求和的最后几位，float32 下这些位根本不存在。网络只有约 3,000 个参数，在 CPU 上用 float64 也足够快。固定 `torch.manual_seed`；`torch.set_num_threads(1)`。

1.2 **生成器 G。** 结构为 2 → 30 → 30 → 30 → 30 → 8，激活函数是 leaky ReLU，输出 y = `remainder(z, 1)`，即 [0, 1) 里的数；输出字为 floor(2¹⁶·y)。z mod 1 对 z 的导数是 1，所以梯度原样传回。

1.3 **对手 P。** 按 §2 的卷积结构。输入是前 7 个 y，目标是第 8 个 y（都在 [0, 1) 里），用 L1 损失。

1.4 **训练循环。** 每次迭代随机抽 2048 个 (s, o)，s 取自 [0, 2¹⁶) 中模 8 不等于 7 的种子（模 8 等于 7 的种子留作验证），o 取自 [0, 2²⁰)。在同一个 batch 上先更新 P 3 次，再更新 G 1 次，G 的损失取 −L1。P 的卷积用一次矩阵乘法计算，结果和 `nn.Conv1d` 完全相同，在 CPU 上快一倍。每 500 次迭代记录一次：
   - P 在留出种子上的 L1；
   - 10⁵ 个输出的频率 χ² p 值；
   - 不同输出值所占的比例；
   - 累计墙钟时间。

1.5 **健康检查。**
   - L1 的"瞎猜水平"是 0.25：目标均匀分布时，最好的常数预测是 0.5，平均绝对误差为 0.25。
   - **预测式目标本身不要求输出均匀。** 如果 G 把输出都推到 0 和 2¹⁶ 两端，P 能达到的最小误差是 0.5，比均匀时的 0.25 还大，G 反而"赢"了。所以训练中必须同时看频率 χ²，不能只看 L1。

1.6 **保存。**
   - `task4/model/task4_gan_weights.npz`：训练后的权重。
   - `task4/model/task4_gan_init_weights.npz`：训练前的随机初始化，用作对照组。
   - `task4/table/task4_training_log.csv` 和 `task4/table/task4_training_meta.csv`（迭代数、总墙钟时间、硬件、torch 和 NumPy 的版本）。
   - `task4/figure/task4_training_curve.png` 和 `.pdf`。
   - 每 2,000 次迭代存一个检查点。如果训练后期变差，按事先写好的规则选检查点（例如：频率 χ² p > 0.01 的检查点里 L1 最大的那个）。

1.7 **NumPy 版生成器。** 测试台和速度测试真正用的是这个版本：

```python
def gan_u32(seed, n, W=GAN_WEIGHTS):
    """n uint32 values. Counter o = 0, 1, ...; one forward pass gives 8 uint16 words = 4 uint32."""
    # seed must be in [0, 2**16) and n <= 4 * 2**20, otherwise raise ValueError
    # words = floor(2**16 * remainder(forward(seed, o), 1)).astype(uint16), shape (n_counters, 8)
    # pack (w0, w1), (w2, w3), (w4, w5), (w6, w7) as hi * 2**16 + lo

def gan(seed, n):
    return gan_u32(seed, n) / 2**32
```

   种子越界或者 n 超出计数器范围时直接报错，不要悄悄取模。Task 2 的 `randu` 遇到偶数种子也是直接报错的。

1.8 **完成标准**（三条都满足才算"训练出来了"）：
   - P 在留出种子上的 L1 ≥ 0.24；
   - 10⁵ 个 uint16 输出的频率 χ² p > 0.01；
   - `gan(seed, n)` 满足 Task 3 的接口：长度为 n，全是有限值，都在 [0, 1) 里，同一个种子调用两次结果相同。

   另外报告、但不作为标准：torch 版（BLAS）和 NumPy 参考版之间不一致的输出个数。NumPy 参考版用固定的求和顺序逐层计算，不调用 BLAS，所以同一个种子在任何机器上都得到逐位相同的输出。torch 版不一致的个数说明：同一组权重，换一种实现，输出就可能不同。

1.9 **后备方案。** 如果到 2 小时墙钟时间还达不到 1.8 的前两条，就换成 LSTM 生成器：隐藏层 32 维，种子经过一个线性层变成初始状态，每步输出 8 个 mod 2¹⁶ 的值，对手和损失都不变。注意 LSTM 用的是 tanh 和 sigmoid，不是分段线性的，步骤 3a 的假设就不再适用，步骤 3 改以 3b 为主。

### 步骤 2：放进测试台（约 1.5 h）

2.1 **引入 Task 3 的测试台。** 把 `task3/task3_statistical_tests.ipynb` 第 2 节的那一格代码（`TESTS`、`GENERATORS`、`evaluate_once`、`evaluate_twice` 以及它们依赖的函数）原样复制到 Task 4 notebook 的一格里，并注明来源 commit（900b683）。Task 2 已经这样做过（Task 2 W1 里的 `randu_task3`）。Task 3 的任何文件都不改。

2.2 **回归检查。** 用复制过来的代码重跑 seed 1235。MT19937 和 PCG64 两行的 p 值必须和 `task3/table/task3_primary_results.csv` 完全相同，这样才能说明我们用的是同一个测试台。

2.3 **参加比较的生成器。** 样本量和参数都相同。

| 名字 | 函数 | 作用 |
|---|---|---|
| MT19937 | Task 3 的 `mt19937` | 人工设计，基准 |
| PCG64 | Task 3 的 `pcg64` | 人工设计，基准 |
| Philox | `np.random.Generator(np.random.Philox(seed)).random(n)` | 计数器式；slide 3 的标题里有它 |
| GAN（训练后） | `gan` | 被测对象 |
| GAN（训练前） | 同一结构，读初始化权重 | 对应论文里"训练前"那一行 |
| 随机网络（同尺度） | 同一结构，随机权重，输出层乘一个常数，使 z 的标准差和训练后的网络相同。这个常数事先用 10⁴ 个样本算好 | **关键对照：训练到底带来了什么** |

   论文说它训练前的生成器几乎通不过任何 NIST 检验。但用原始整数输入时，随机权重的输出 z 就已经有几千大，z mod 1 绕了很多圈：试跑中未训练网络的输出字已经通过了频率 χ² 检验，不同值的比例也和独立均匀的情况一致。"同尺度随机网络"再把尺度对齐到训练后的网络：如果一个没学过任何东西、但尺度相同的网络也一样能通过检验，那么随机性其实来自 mod 2¹⁶ 截取大数的低位，而不是来自 GAN 训练。

2.4 **Run A：和 Task 3 完全相同的设置。** 跑 `evaluate_once(seed=1235, n=10241)` 和 `evaluate_twice(seed=2027)`（100 块，每块 10,241 个数）。输出 `task4_primary_results.csv` 和 `task4_second_level_results.csv`，列名和 Task 3 的 CSV 相同，可以直接接在 Task 3 的表下面。

2.5 **Run B：多种子。** 用 `np.random.default_rng(2026).choice(2**16, 10, replace=False)` 从 [0, 2¹⁶) 里固定抽 10 个种子，所有生成器用同一组种子。每个种子跑一次 `evaluate_twice`。这样每个（生成器，检验）有 10 × 100 = 1,000 个一级 p 值和 10 个二级 KS p 值。
   - 种子之间要相距很远。网络对 s 也是分段线性的，相邻种子（比如 1235 和 1236）的序列在 mod 之前很可能只差一个常数，二者高度相关。这一点本身可以做成一个可选检验（3c）。

2.6 **统计量和判定规则**（写进 notebook，看结果之前不再改）：
   - 每个（生成器，检验）：1,000 个 p 值中 p < 0.05 的比例，配 95% Clopper–Pearson 区间，与 0.05 比较。
   - 相对差异：GAN 和 PCG64 的拒绝数做 Fisher 精确检验。
   - p 值分布：10 个箱的直方图加 χ² 均匀性检验；10 个二级 KS p 值里小于 0.05 的个数（理想情况下期望 0.5 个）。
   - 判定：拒绝比例的 Clopper–Pearson 区间不含 0.05，**并且** Fisher 检验 p < 0.01，才说 GAN 在这个检验上"明显比 PCG64 差"。
   - triplet planes 是专门为 RANDU 设计的确认性检验，单独报告，不计入"6 个通用检验"的通过率。这和 Task 3 的做法一致。
   - 这一步用 SciPy 的 `binomtest` 和 `fisher_exact`；Task 3 只在验证格里用 SciPy，Task 4 在统计汇总里用，需要在 notebook 开头写明。

2.7 **输出。** `task4_multiseed_rejections.csv`（每个生成器 × 每个检验一行）和 `task4_multiseed_summary.csv`（每个生成器一行，6 个通用检验合起来算）；`task4_pvalue_histograms.png` 和 `.pdf`（GAN、同尺度随机网络、PCG64 并排）；幻灯片版 `task4_slide_pvalues.png` 和 `.pdf`。

### 步骤 3：尝试推翻它（约 1.5 h，分两部分）

**3a 结构检验（白盒，0.5 h，第一梯队）**

从 §2 的观察出发，在看任何输出之前写好假设和检验。这和 Task 3 从 RANDU 的递推式推出 triplet planes 检验是同一种做法。

- 在浮点序列里，x_i、x_{i+4}、x_{i+8} 是同一个输出位置在相邻三个计数器上的值。如果这三个计数器落在同一个线性区间，那么 (x_{i+8} − 2x_{i+4} + x_i) mod 1 与 0 的距离不超过约 2⁻¹⁶。
- 检验方法：把序列切成互不重叠的 12 个数一组，每组得到 4 个残差。它们互不重叠，在 H0 下各自均匀。数一数有多少个残差落在 0 附近 tol = 2⁻¹⁴ 以内；H0 下每个残差落进去的概率是 2·tol = 2⁻¹³，用二项分布右尾算 p 值。代码直接改写 Task 3 的 `triplet_plane_test`，最后一个数同样留作随机化用。
- 函数签名是 `test(x) -> p_value`，所以可以直接加进 `TESTS`，对所有生成器都跑。RANDU、MT19937、PCG64、Philox 是阴性对照。
- 对应 Task 2 里"15 个平面"的那个数：固定种子，统计 o 从 0 到 2²⁰ − 1 的过程中隐藏层的激活模式改变了多少次，也就是这条直线被分成了多少个线性区间。再画 w₀(o) 对 o 的图（取前 2,000 个 o），看能不能看到锯齿。
- 输出：`task4_structure_test.csv`；`task4_counter_sawtooth.png` 和 `.pdf`。
- 如果线性区间很短，大多数相邻三个计数器都跨了区间，3a 就推不翻它。这时如实报告，转向 3b。

**3b 更强的预测网络（黑盒，1 h，第二梯队）**

- 任务：用前 k = 16 个浮点数（跨 4 个计数器）预测下一个数的最高位，即 x ≥ 0.5 与否，做二分类。用比特而不是 L1，是因为在 H0 下准确率服从 Binomial(N, 0.5)，p 值是精确的。
- 模型：MLP，结构为 16 → 256 → 256 → 1，比 GAN 训练时的对手大得多；Adam，固定 epoch 数。所有生成器用同一个模型和同一组超参数，事先定好。
- 数据：训练用 8 个种子，每个种子 2¹⁸ 个数；测试用另外 2 个种子，每个种子 2¹⁷ 个数。**测试种子必须和训练种子不同**，否则网络只是记住了一条序列，不算推翻。
- 比较对象：
  - GAN（训练后）和同尺度随机网络；
  - PCG64、MT19937：阴性对照，准确率应该在 50% 左右；
  - RANDU：阳性对照。u_{k+2} = frac(6u_{k+1} − 9u_k) 是一个有 15 段的分段线性函数，ReLU 网络应该学得会。如果网络从数据里自己找到了这个关系，就是"AI 当检验者"重新发现了 Task 2 的 15 个平面，这正是结论 3 的直接证据。
- 同时报告 GAN 训练时用的那个小对手在同一测试集上的准确率。如果小对手约 50%，大网络明显高于 50%，就是"通过了训练它的那个检验，却被更强的检验推翻"。
- 输出：`task4_predictor_results.csv`，列为生成器、测试样本数、准确率、95% 区间、单侧二项检验 p 值。

### 步骤 4：速度对比（约 0.75 h）

4.1 **任务：** 生成 10⁶ 个 32 位无符号整数。

| 生成器 | 调用 |
|---|---|
| PCG64 | `np.random.Generator(np.random.PCG64(s)).integers(0, 2**32, 10**6, dtype=np.uint32)` |
| Philox | 同上，换成 `np.random.Philox(s)`。注意 NumPy 的 Philox 是 4×64-10 版本，PyTorch 在 GPU 上用的是 4×32-10 |
| MT19937 | 同上，顺带测 |
| GAN | `gan_u32(s, 10**6)`：250,000 次前向传播，NumPy float64，一次成批算完 |
| GAN（torch，可选） | 同一个网络在 torch CPU 上成批推理 |

4.2 **计时方法。** 用 timeit，先预热一次，重复 7 次，报告中位数和最小值。线程数分两组：一组 `OMP_NUM_THREADS=1`，一组用默认线程数。记录 CPU 型号、NumPy 版本和线程数。

4.3 **训练时间单独一行。** 取 `task4_training_meta.csv` 里的总墙钟时间和迭代数。这是一次性成本，不和生成时间相加。

4.4 **每个 32 位输出的计算量。** GAN 一次前向传播约 2 × (2·30 + 3·30·30 + 30·8) = 6,000 次浮点运算，产出 4 个 32 位数，平均每个约 1,500 次。PCG64 每个 64 位输出只需要一次 128 位乘加和一次输出置换。

4.5 **输出。** `task4_speed.csv`；幻灯片版条形图 `task4_slide_speed.png` 和 `.pdf`，纵轴用对数刻度。

### 步骤 5：时间线和反方向的影响（约 1.25 h，可以并行）

5.1 **时间线表** `task4_timeline.csv`，列为：年份、生成器、作者、类型、能证明的性质、被检验推翻的记录、主要使用者。初稿：

| 年份 | 生成器 | 能证明的性质 | 被推翻的记录 / 已知缺陷 | 主要使用者 |
|---|---|---|---|---|
| 1998 | MT19937（Matsumoto & Nishimura） | 周期 2¹⁹⁹³⁷ − 1；32 位精度下 623 维均匀分布 | 不通过 TestU01 BigCrush 的线性复杂度检验（L'Ecuyer & Simard 2007） | Python `random`、R；PyTorch 的 CPU 生成器 |
| 2003 | xorshift（Marsaglia） | 周期 2ᵏ − 1（GF(2) 上的线性代数） | 不通过 TestU01 的多项检验（Panneton & L'Ecuyer 2005） | xoshiro 的前身 |
| 2011 | Philox、Threefry（Salmon et al.） | 对每个密钥，轮函数是计数器空间上的双射，所以周期等于计数器空间（Philox4×32 为 2¹²⁸），整个周期里每个值恰好出现一次 | 通过 BigCrush，但这是经验结果，不是证明 | PyTorch（GPU 上用 Philox）、JAX（默认 threefry2x32）、NumPy 的 Philox、cuRAND |
| 2014 | PCG（O'Neill） | 周期 2¹²⁸：底层的 128 位 LCG 满足 **Knuth 的 Theorem A**，也就是 Task 2 W2 验证过的那个定理；输出置换掩盖了 LCG 的格结构 | 大规模并行使用时被发现有统计缺陷，NumPy 因此增加了 PCG64DXSM（待核对） | NumPy 的默认生成器（1.17 起） |
| 2018 | xoshiro、xoroshiro（Blackman & Vigna） | 周期 2²⁵⁶ − 1（xoshiro256）；线性引擎加扰码器 | xoroshiro128+ 的低位线性复杂度低，不通过线性检验（Lemire & O'Neill 2019） | Julia、.NET、Lua 5.4（待核对） |
| 2018 | GAN PRNG（De Bernardi et al.） | **没有**：G 不是双射，没有周期保证，也没有均匀分布保证 | 本项目步骤 3 | 没有 |

5.2 **要写清楚的三点。**
   - 主流生成器都是人工设计的。它们可证明的性质来自代数结构：模运算、GF(2) 上的线性、双射。神经网络生成器一条都没有。
   - **"可证明的性质"不等于"被证明是随机的"。** xorshift 和 MT19937 都有完整的周期证明，照样被检验推翻。这和 Task 2 的 RANDU 是同一个现象：周期达到最大的 2²⁹，三元组却全落在 15 个平面上。它也和 Task 3 的结果呼应：MT19937 通过了我们全部 6 个通用检验，但 BigCrush 的线性复杂度检验能推翻它。
   - **反方向的影响。** GPU 上成千上万个线程需要各自独立、可复现的随机数流。计数器式生成器满足"第 i 个数 = f_key(i)"，任何线程都能直接算出任意位置的数，不必按顺序推进状态。所以 PyTorch 在 GPU 上用 Philox，JAX 默认用 Threefry。这两个生成器是 2011 年 D. E. Shaw Research 为分子动力学等高性能计算设计的。深度学习是它们最大的使用者，不是它们诞生的原因。

5.3 **一个串联点。** 论文里的 GAN 生成器 G(s, o) 在形式上**也是计数器式的**：种子相当于密钥，o 相当于计数器。区别只在混合函数：Philox 的混合函数是可证明的双射，GAN 的是学出来的分段线性函数。这一句可以把 slide 1、2、4 串起来。

5.4 **核对引用。** 写进 slide 之前逐条核对。本计划里只有 De Bernardi 等人这一篇已经对照原文核对过，标了"待核对"的条目尤其要查。

---

## 5. 结果不如预期时怎么写

| 情况 | 怎么写 | 结论是否改变 |
|---|---|---|
| GAN 在 Run A 或 Run B 的通用检验里就明显比 PCG64 差 | "连标准检验都没通过"，再用 3a、3b 解释原因 | 结论 1 改成"连一部分检验也通不过"，主线不变 |
| GAN 通过通用检验，被 3a 或 3b 推翻 | 最理想的情况：RANDU 的故事重演 | 不变 |
| 同尺度随机网络和训练后的网络一样好 | 如实报告：随机性来自 mod 截取低位，不是来自学习 | 加强结论 1 |
| 3a 和 3b 都推不翻 | "我们的检验没有推翻它"，这正是"不能被证明"的另一面。再加上它没有任何可证明的性质、速度慢几个数量级 | 结论 1 只保留后半句 |
| 训练不收敛，换成 LSTM | 写明换的原因和时间点 | 不变 |

无论哪种结果，项目主线都成立。所以检验方法和判定规则都要在看结果之前写进 notebook，和 Task 3 一样做到事先确定（pre-specified）。

---

## 6. 和其他 task 的连接

| Task | 连接点 | Task 4 怎么用 |
|---|---|---|
| Task 1：平方取中法、Algorithm K | Knuth 设计了一个极其复杂的"随机"算法，结果它收敛到一个不动点：复杂不等于随机 | 神经网络生成器是现代版的 Algorithm K：3,000 个参数也换不来任何可证明的性质 |
| Task 2：Theorem A、RANDU、谱检验 | 人工设计的生成器有证明（周期），缺陷也能从代数结构里精确推出来 | PCG 的周期就是 Theorem A；GAN 的分段线性结构对应 RANDU 的 15 个平面；3b 用 RANDU 当阳性对照 |
| Task 3：测试台 | `TESTS`、`evaluate_once`、`evaluate_twice`、α = 0.05、两层检验；triplet planes 是从递推式推出来的确认性检验 | 原样复用；3a 的结构检验和 triplet planes 是同一类；结果 CSV 和 Task 3 同格式 |

### deck 里 Task 4 的 4 页预留页

| 预留页标题 | 内容来自 |
|---|---|
| Neural-network generators in the literature | §2、步骤 5.3 |
| A small GAN generator on our test bench | 步骤 1、步骤 2 的 Run A 表格（含对照组） |
| Pass rates and speed compared with PCG64 and Philox | 步骤 2 的 Run B、步骤 4 |
| Why mainstream generators are still designed by hand | 步骤 5 |

**缺口：步骤 3 没有对应的页**，而它是 Task 4 里唯一直接对应项目主线的结果。建议和负责 deck 的 Yiduo 商量：把第 2 页改成 "Passes the battery, fails a test built from its structure"，或者增加一页。`ppt/` 不在 `task4/` 里，我们不直接改。

---

## 7. 风险

| 风险 | 应对 |
|---|---|
| 本机没有 PyTorch | 在 Colab 上训练；评估部分只用 NumPy |
| 训练不稳定（论文也报告过） | lr 降到 1e-3；按 1.6 的规则选检查点 |
| 输出被推到两端（见 1.5） | 训练中监控频率 χ² |
| 浮点结果换一种实现就不一致 | 训练和推理都用 float64；NumPy 参考版用固定求和顺序，不调用 BLAS；记录和 torch 版不一致的个数 |
| NumPy 版本不同导致 2.2 的回归检查不过 | 记录版本；Task 3 的结果来自 NumPy 2.0.2 |
| 时间不够 | 按 §3 的梯队砍：保留步骤 1、步骤 2 的 Run A、3a、4、5；先砍 Run B 和 3b |

---

## 8. 文件清单

```
task4/
├── IMPLEMENTATION_PLAN.md            本文件
├── task4_neural_prng.ipynb           唯一的 notebook；TRAIN = False 时直接读取保存的权重
├── model/
│   ├── task4_gan_weights.npz
│   └── task4_gan_init_weights.npz
├── table/
│   ├── task4_training_log.csv
│   ├── task4_training_meta.csv
│   ├── task4_primary_results.csv         与 Task 3 同格式
│   ├── task4_second_level_results.csv    与 Task 3 同格式
│   ├── task4_multiseed_rejections.csv
│   ├── task4_multiseed_summary.csv       每个生成器把 6 个通用检验合起来的拒绝率
│   ├── task4_structure_test.csv
│   ├── task4_predictor_results.csv
│   ├── task4_speed.csv
│   └── task4_timeline.csv
└── figure/                               每张图都存 .png 和 .pdf
    ├── task4_training_curve
    ├── task4_pvalue_histograms
    ├── task4_counter_sawtooth
    ├── task4_slide_pvalues
    └── task4_slide_speed
```

notebook 的分节仿照 Task 2（W1–W9）：

- **T0** 设定和路径（`TRAIN` 开关；输出写到 `table/` 和 `figure/`，不要像 Task 3 那样写到 notebook 旁边）
- **T1** Task 3 测试台（复制的代码）和回归检查
- **T2** GAN 的结构和训练（步骤 1，只有 `TRAIN = True` 时才运行）
- **T3** NumPy 版生成器和接口检查（1.7、1.8）
- **T4** Run A（2.4）
- **T5** Run B（2.5、2.6）
- **T6** 结构检验（3a）
- **T7** 更强的预测网络（3b）
- **T8** 速度对比（步骤 4）
- **T9** 时间线表（步骤 5）
- **T10** 幻灯片用图
- **T11** 分析用的数字：报告和 slide 里引用的每个数字都出自这一格

---

## 9. 参考文献

- De Bernardi, M., Khouzani, M. H. R., & Malacaria, P. (2018). Pseudo-random number generation using generative adversarial networks. arXiv:1810.00378.（已核对原文）
- Matsumoto, M., & Nishimura, T. (1998). Mersenne Twister: A 623-dimensionally equidistributed uniform pseudo-random number generator. *ACM TOMACS*, 8(1), 3–30.
- Marsaglia, G. (2003). Xorshift RNGs. *Journal of Statistical Software*, 8(14).
- Panneton, F., & L'Ecuyer, P. (2005). On the xorshift random number generators. *ACM TOMACS*, 15(4), 346–361.
- L'Ecuyer, P., & Simard, R. (2007). TestU01: A C library for empirical testing of random number generators. *ACM TOMS*, 33(4), Article 22.
- Salmon, J. K., Moraes, M. A., Dror, R. O., & Shaw, D. E. (2011). Parallel random numbers: As easy as 1, 2, 3. *Proceedings of SC '11*.
- O'Neill, M. E. (2014). PCG: A family of simple fast space-efficient statistically good algorithms for random number generation. Technical Report HMC-CS-2014-0905, Harvey Mudd College.
- Blackman, D., & Vigna, S. (2021). Scrambled linear pseudorandom number generators. *ACM TOMS*, 47(4). arXiv:1805.01407 (2018).
- Lemire, D., & O'Neill, M. E. (2019). Xorshift1024*, xorshift1024+, xorshift128+ and xoroshiro128+ fail statistical tests for linearity. *Journal of Computational and Applied Mathematics*, 350, 139–142.
- Knuth, D. E. (1997). *The Art of Computer Programming, Vol. 2: Seminumerical Algorithms* (3rd ed.). Addison-Wesley.
