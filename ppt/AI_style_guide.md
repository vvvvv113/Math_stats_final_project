# 用 AI 做同一风格的 PPT 页面

这份说明给组员用：照着做，AI 生成的页面就能和 `presentation.pptx` 里的 Task 2 部分保持同一风格。

## 1. 需要准备的东西

| 东西 | 在哪里 | 用来做什么 |
|---|---|---|
| `ppt/presentation.pptx` | 仓库里 | 最终的 PPT。你的预留页已经放好了：标题有了，内容区是一块浅色占位 |
| `ppt/presentation.html` + `ppt/theme.css` | 仓库里 | 同一套设计的网页版。把它们发给 AI，它能直接看到风格 |
| 你自己 task 文件夹里的 `figure/*.png` 和 `table/*.csv` | `taskN/` | 页面里要放的图和数字 |
| 一个能读文件的 AI | Claude（推荐）、ChatGPT 等 | 生成页面 |

把下面三样一起发给 AI：
1. 第 3 节的 prompt；
2. `theme.css` 和 `presentation.html` 两个文件，或者 PPT 里 Task 2 几页的截图；
3. 你这部分的内容：结论、数字、图。

## 2. 三种做法，选一种

- **A. 直接在 PPT 里改（最简单）。** 在 `presentation.pptx` 里复制一张 Task 2 的页面，换成你的内容。表格、浅色底块、标题都已经设好格式了。
- **B. 让 AI 写 HTML 页面。** 把 prompt 和 `theme.css`、`presentation.html` 一起发给 AI，让它为你的预留页各写一个 `<section class="slide">`，只能用 `theme.css` 里已有的 class。生成的内容贴进 `presentation.html`，再交给 Yiduo 统一转成 pptx。
- **C. 让 AI 直接生成 .pptx。** 用 python-pptx 或 pptxgenjs 都可以，但一定要把第 3 节的规格原样给它。生成之后请对照第 4 节的清单检查。

## 3. Prompt（整段复制，再把方括号里的内容换成你的）

```text
You are designing slides for a university course presentation (Math Stats final
project). Match the existing deck exactly; the files theme.css and presentation.html
(or the attached screenshots) show the style. I need slides for [Task N: topic].
Content for each slide is below.

STYLE: polished, modern academic. Typeset with care; never decorative. Hierarchy
comes from colour, weight, size and white space.

CANVAS: 960 x 540 px (16:9, 10 x 5.625 in). Margins: 64 px left and right, 44 px top.
Content stays above y = 490 px; the slide number sits bottom right.

FONT: Arial only. Sizes in px (pt in brackets):
  slide title 30 (22.5) bold; key sentence 24 (18); body 20 (15); table text 18 (13.5);
  notes, captions, table headers 16 (12); nothing smaller than 14 (10.5).
  Line height about 1.4 x the font size.

COLOURS (no others):
  titles #123A8F (navy)        body text #26303D (dark gray)
  emphasis #2454D6 (blue)      notes and captions #737982 (gray)
  accent #CE743A (orange), at most once per slide, for one reference value or contrast
  rules #C3CCDB, row separators and table header fill #E2E8F2
  light fill #E8EFFD, placeholder panel #F4F7FD, background #FFFFFF
  section divider slides: navy #123A8F background, white title, #B9C9EE secondary text

ALLOWED ELEMENTS:
  - a light fill block (#E8EFFD, no border, square corners) behind a theorem, a key
    takeaway or a side note; use it on some slides, not all
  - thin horizontal hairlines
  - tables: filled header row (#E2E8F2, navy bold 16 px), hairline row separators,
    no vertical lines, numbers right-aligned, at most one highlighted row (#E8EFFD
    fill, values in blue bold)
  - derivations as aligned rows: formula on the left (20 px), its justification on
    the right in gray (16 px); the key line in blue bold
  - figures with a caption below that starts with a bold navy label, e.g. "(a) Default view."

FORBIDDEN: KPI cards, dashboard layouts, rounded corners, shadows, gradients,
icons, decorative shapes, vertical accent bars or side stripes, underlines under
titles, oversized numbers, the "small gray label + huge coloured number" pattern,
centred body text, a single word alone on the last line.

LAYOUT: choose the layout from what the slide has to say (figure + reading,
derivation, table + takeaway, comparison). Do not repeat one template on every
slide. Spread content over the page; avoid an empty bottom half. Every number
must come from my data below; do not invent results.

SLIDES:
1. Title: [...]
   Message: [one sentence]
   Content: [numbers / figure file / table]
2. ...
```

## 4. 交稿前检查

- [ ] 只用 Arial；标题 30 px（22.5 pt），没有任何文字小于 14 px（10.5 pt）。
- [ ] 只用上面列出的颜色；橙色每页最多用一次。
- [ ] 没有卡片、圆角、阴影、渐变、图标、竖条，标题下面没有下划线。
- [ ] 表格用浅色表头，行之间只有细横线，数字右对齐。
- [ ] 最后一行没有单独一个词；数字和单位没有被拆到两行。
- [ ] 每个数字都能在你的 `table/*.csv` 或 notebook 输出里找到。
- [ ] 图是用 matplotlib 默认样式直接画的，同时存了 .png 和 .pdf。放进幻灯片的版本字号 16 pt、无标题，见第 5 节。

## 5. 给幻灯片用的图

参照 `task2/task2_randu_spectral.ipynb` 里 slide figures 那一格：

```python
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 16, 'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans']})
fig, ax = plt.subplots(figsize=(7.6, 4.6))   # about the size it takes on the slide
# ... plot; no title: the slide title carries it
fig.savefig('figure/taskN_slide_xxx.png', dpi=200, bbox_inches='tight')
fig.savefig('figure/taskN_slide_xxx.pdf', bbox_inches='tight')
```

图在幻灯片上大约占 300–550 px 宽。按这个尺寸画，图里 16 pt 的字放到页面上仍然不小于 14 px。
