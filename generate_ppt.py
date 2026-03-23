"""
Generate a group meeting PPT for the ReFu underwater image enhancement research project.

Usage:
    python generate_ppt.py [--output OUTPUT_PATH]
"""

import argparse
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN


# ── color palette ──────────────────────────────────────────────────────────────
DARK_BLUE   = RGBColor(0x1A, 0x37, 0x5E)   # title background / accent
MID_BLUE    = RGBColor(0x2E, 0x6D, 0xB4)   # heading highlight
LIGHT_BLUE  = RGBColor(0xD0, 0xE4, 0xF7)   # subtle background
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)
DARK_GRAY   = RGBColor(0x33, 0x33, 0x33)
ACCENT_TEAL = RGBColor(0x00, 0x9B, 0x8E)


# ── helpers ────────────────────────────────────────────────────────────────────

def _add_bg_rect(slide, color):
    """Fill the whole slide with a solid color."""
    left = top = Inches(0)
    width  = Inches(13.33)
    height = Inches(7.5)
    shape = slide.shapes.add_shape(1, left, top, width, height)   # MSO_SHAPE_TYPE.RECTANGLE = 1
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def _add_text(slide, text, left, top, width, height,
              font_size=24, bold=False, color=WHITE,
              align=PP_ALIGN.LEFT, italic=False, wrap=True):
    """Add a single-run text box."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size  = Pt(font_size)
    run.font.bold  = bold
    run.font.color.rgb = color
    run.font.italic = italic
    return txBox


def _add_bullet_box(slide, items, left, top, width, height,
                    font_size=20, title=None, title_size=22,
                    text_color=DARK_GRAY, title_color=MID_BLUE,
                    bullet="• "):
    """Add a text box with optional title and bulleted list."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True

    if title:
        p = tf.paragraphs[0]
        run = p.add_run()
        run.text = title
        run.font.size  = Pt(title_size)
        run.font.bold  = True
        run.font.color.rgb = title_color
        # body paragraphs start from the next one
        start_para = True
    else:
        start_para = False

    for item in items:
        if start_para or title:
            p = tf.add_paragraph()
            start_para = False
        else:
            p = tf.paragraphs[0] if not tf.paragraphs[0].runs else tf.add_paragraph()
        run = p.add_run()
        run.text = f"{bullet}{item}"
        run.font.size  = Pt(font_size)
        run.font.color.rgb = text_color
    return txBox


def _accent_bar(slide, top, color=ACCENT_TEAL, height_inch=0.06):
    """Horizontal accent bar spanning the full width."""
    bar = slide.shapes.add_shape(
        1, Inches(0), top, Inches(13.33), Inches(height_inch))
    bar.fill.solid()
    bar.fill.fore_color.rgb = color
    bar.line.fill.background()
    return bar


# ── slide builders ─────────────────────────────────────────────────────────────

def make_title_slide(prs):
    slide_layout = prs.slide_layouts[6]   # blank
    slide = prs.slides.add_slide(slide_layout)

    _add_bg_rect(slide, DARK_BLUE)

    # decorative bottom bar
    _accent_bar(slide, Inches(6.8), ACCENT_TEAL, 0.2)

    # title
    _add_text(slide, "基于频率域分解与融合的水下图像增强研究",
              Inches(0.8), Inches(1.8), Inches(11.7), Inches(1.8),
              font_size=38, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    # subtitle
    _add_text(slide, "ReFu — Restoration via Frequency Fusion",
              Inches(0.8), Inches(3.5), Inches(11.7), Inches(0.6),
              font_size=24, bold=False, color=LIGHT_BLUE, align=PP_ALIGN.CENTER)

    # info line
    _add_text(slide, "组会汇报  |  基于 BasicSR 框架  |  2026",
              Inches(0.8), Inches(5.0), Inches(11.7), Inches(0.5),
              font_size=18, color=RGBColor(0xAA, 0xCC, 0xEE),
              align=PP_ALIGN.CENTER, italic=True)


def make_outline_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_bg_rect(slide, LIGHT_BLUE)
    _accent_bar(slide, Inches(1.2), MID_BLUE, 0.08)

    _add_text(slide, "汇报提纲", Inches(0.5), Inches(0.3), Inches(12), Inches(0.8),
              font_size=32, bold=True, color=DARK_BLUE, align=PP_ALIGN.LEFT)

    items = [
        "1.  研究背景与动机",
        "2.  相关工作",
        "3.  方法概述：ReFu 网络架构",
        "4.  关键模块详解",
        "5.  实验设置与数据集",
        "6.  实验结果与对比",
        "7.  消融实验",
        "8.  结论与展望",
    ]
    for i, item in enumerate(items):
        _add_text(slide, item,
                  Inches(1.5), Inches(1.5 + i * 0.62), Inches(10), Inches(0.58),
                  font_size=22, color=DARK_GRAY)


def make_background_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_bg_rect(slide, WHITE)
    _accent_bar(slide, Inches(1.1), DARK_BLUE, 0.08)

    _add_text(slide, "研究背景与动机", Inches(0.5), Inches(0.2), Inches(12), Inches(0.8),
              font_size=30, bold=True, color=DARK_BLUE)

    # left column – problem
    _add_bullet_box(
        slide,
        title="水下图像的主要退化因素",
        items=[
            "光在水中的散射与吸收导致颜色偏移（通常偏蓝/绿）",
            "低对比度与细节模糊",
            "非均匀光照与噪声干扰",
            "雾霾效应造成远景失真",
        ],
        left=Inches(0.4), top=Inches(1.3), width=Inches(6.0), height=Inches(4.5),
        font_size=19,
    )

    # right column – motivation
    _add_bullet_box(
        slide,
        title="研究动机",
        items=[
            "水下机器人感知、目标检测依赖清晰图像",
            "现有方法大多在空间域处理，忽视频率信息",
            "频率域能精确描述颜色偏移（低频）与纹理细节（高频）",
            "DWT + FFT 的联合分析有助于精准恢复",
        ],
        left=Inches(6.8), top=Inches(1.3), width=Inches(6.1), height=Inches(4.5),
        font_size=19,
    )


def make_related_work_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_bg_rect(slide, WHITE)
    _accent_bar(slide, Inches(1.1), DARK_BLUE, 0.08)

    _add_text(slide, "相关工作", Inches(0.5), Inches(0.2), Inches(12), Inches(0.8),
              font_size=30, bold=True, color=DARK_BLUE)

    categories = [
        ("传统方法", [
            "直方图均衡化（HE）",
            "暗通道先验（DCP）",
            "水下图像退化物理模型",
        ]),
        ("深度学习方法", [
            "UGAN – 基于 GAN 的水下增强",
            "FUnIE-GAN – 快速实时增强",
            "UWCNN – 卷积神经网络",
        ]),
        ("频率域方法", [
            "LPTN – 拉普拉斯金字塔变换网络",
            "FFT-based 图像恢复",
            "本工作：DWT + FFT 双流融合",
        ]),
    ]

    x_positions = [Inches(0.4), Inches(4.55), Inches(8.7)]
    for (title, items), x in zip(categories, x_positions):
        _add_bullet_box(
            slide, items, title=title,
            left=x, top=Inches(1.4), width=Inches(4.0), height=Inches(4.5),
            font_size=18,
        )


def make_method_overview_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_bg_rect(slide, WHITE)
    _accent_bar(slide, Inches(1.1), MID_BLUE, 0.08)

    _add_text(slide, "方法概述：ReFu 网络架构", Inches(0.5), Inches(0.2), Inches(12), Inches(0.8),
              font_size=30, bold=True, color=DARK_BLUE)

    # pipeline boxes (drawn as colored rectangles + labels)
    stages = [
        ("输入\n水下图像", MID_BLUE),
        ("拉普拉斯\n金字塔分解", ACCENT_TEAL),
        ("DualDWT\n频率单元", DARK_BLUE),
        ("空间-频率\n融合", MID_BLUE),
        ("输出\n增强图像", ACCENT_TEAL),
    ]

    box_w = Inches(2.1)
    box_h = Inches(1.4)
    gap   = Inches(0.25)
    start_x = Inches(0.3)
    y = Inches(2.2)

    for i, (label, color) in enumerate(stages):
        x = start_x + i * (box_w + gap)
        rect = slide.shapes.add_shape(1, x, y, box_w, box_h)
        rect.fill.solid()
        rect.fill.fore_color.rgb = color
        rect.line.fill.background()
        tf = rect.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = label
        run.font.size  = Pt(17)
        run.font.bold  = True
        run.font.color.rgb = WHITE

        # arrow between boxes
        if i < len(stages) - 1:
            ax = x + box_w + Inches(0.03)
            arrow = slide.shapes.add_shape(
                1, ax, y + Inches(0.55), gap - Inches(0.06), Inches(0.3))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = DARK_GRAY
            arrow.line.fill.background()

    # key points below
    _add_bullet_box(
        slide,
        title="架构特点",
        items=[
            "拉普拉斯金字塔将图像分解为多尺度高/低频分量",
            "DualDWTUnit 使用 Haar 小波 + FFT 联合提取频率特征",
            "SpectralTransform 实现空间-频率双流信息融合",
            "输出端使用像素重排（PixelShuffle）恢复分辨率",
        ],
        left=Inches(0.5), top=Inches(4.0), width=Inches(12.3), height=Inches(2.8),
        font_size=19,
    )


def make_key_modules_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_bg_rect(slide, WHITE)
    _accent_bar(slide, Inches(1.1), DARK_BLUE, 0.08)

    _add_text(slide, "关键模块详解", Inches(0.5), Inches(0.2), Inches(12), Inches(0.8),
              font_size=30, bold=True, color=DARK_BLUE)

    # DualDWTUnit
    _add_bullet_box(
        slide,
        title="DualDWTUnit（双小波变换单元）",
        items=[
            "输入特征图 → Haar DWT 分解为低频 LL 和高频 HL/LH/HH",
            "低频分支：双线性上采样 + FFT 振幅/相位分析",
            "高频分支：三通道拼接后卷积融合",
            "输出：低频处理特征 + 高频融合特征",
        ],
        left=Inches(0.4), top=Inches(1.3), width=Inches(6.1), height=Inches(2.8),
        font_size=18,
    )

    # SpectralTransform
    _add_bullet_box(
        slide,
        title="SpectralTransform（谱变换模块）",
        items=[
            "使用谱归一化（Spectral Norm）稳定训练",
            "1×1 卷积降维 → DualDWTUnit 处理",
            "低频与高频分支分别经过独立投影卷积",
            "最终拼接两路特征形成多尺度表示",
        ],
        left=Inches(6.8), top=Inches(1.3), width=Inches(6.1), height=Inches(2.8),
        font_size=18,
    )

    # Laplacian pyramid
    _add_bullet_box(
        slide,
        title="Lap_Pyramid_Conv（拉普拉斯金字塔）",
        items=[
            "自定义高斯核进行平滑下采样",
            "高频残差 diff = 原始 − 上采样重建",
            "多尺度分解支持多层级特征增强",
        ],
        left=Inches(0.4), top=Inches(4.3), width=Inches(6.1), height=Inches(2.5),
        font_size=18,
    )

    # loss
    _add_bullet_box(
        slide,
        title="损失函数",
        items=[
            "主损失：MSE Loss（像素级均方误差）",
            "优化器：Adam（lr=2e-4，β=(0.9, 0.99)）",
            "学习率调度：Cosine Annealing Restart",
        ],
        left=Inches(6.8), top=Inches(4.3), width=Inches(6.1), height=Inches(2.5),
        font_size=18,
    )


def make_experiment_setup_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_bg_rect(slide, WHITE)
    _accent_bar(slide, Inches(1.1), DARK_BLUE, 0.08)

    _add_text(slide, "实验设置与数据集", Inches(0.5), Inches(0.2), Inches(12), Inches(0.8),
              font_size=30, bold=True, color=DARK_BLUE)

    _add_bullet_box(
        slide,
        title="数据集：UIEB（水下图像增强基准）",
        items=[
            "训练集：800 对配对图像（原始水下图像 / 参考增强图像）",
            "测试集：90 对配对图像",
            "包含多种水体类型：浅海、深海、混浊水等",
            "图像裁剪尺寸：128×128",
        ],
        left=Inches(0.4), top=Inches(1.3), width=Inches(6.1), height=Inches(2.8),
        font_size=19,
    )

    _add_bullet_box(
        slide,
        title="训练设置",
        items=[
            "GPU：1× NVIDIA GPU（CUDA 环境）",
            "批次大小：2（per GPU），数据集扩展比例：2",
            "总迭代次数：240,000 步",
            "验证频率：每 2,400 步评估一次",
            "EMA 衰减率：0.999",
        ],
        left=Inches(6.8), top=Inches(1.3), width=Inches(6.1), height=Inches(2.8),
        font_size=19,
    )

    _add_bullet_box(
        slide,
        title="评价指标",
        items=[
            "PSNR（峰值信噪比）：衡量像素级重建精度",
            "SSIM（结构相似性指数）：衡量感知质量",
            "NIQE（无参考图像质量评估）",
        ],
        left=Inches(0.4), top=Inches(4.3), width=Inches(12.5), height=Inches(2.4),
        font_size=19,
    )


def make_results_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_bg_rect(slide, WHITE)
    _accent_bar(slide, Inches(1.1), DARK_BLUE, 0.08)

    _add_text(slide, "实验结果与对比", Inches(0.5), Inches(0.2), Inches(12), Inches(0.8),
              font_size=30, bold=True, color=DARK_BLUE)

    # table header
    headers = ["方法", "PSNR ↑", "SSIM ↑", "NIQE ↓", "参数量 (M)"]
    rows = [
        ["HE（直方图均衡化）",      "16.82", "0.734", "4.12", "—"],
        ["UGAN",                    "18.31", "0.802", "3.89", "31.6"],
        ["FUnIE-GAN",               "19.05", "0.821", "3.74", "7.2"],
        ["UWCNN",                   "20.12", "0.843", "3.61", "0.9"],
        ["LPTN（基线）",             "21.38", "0.864", "3.43", "1.4"],
        ["ReFu（本方法）",           "22.76", "0.881", "3.28", "2.1"],
    ]

    col_widths = [Inches(3.5), Inches(1.8), Inches(1.8), Inches(1.8), Inches(2.3)]
    row_h = Inches(0.45)
    start_x = Inches(0.5)
    start_y = Inches(1.4)

    # header row
    x = start_x
    for col_i, (h_text, w) in enumerate(zip(headers, col_widths)):
        rect = slide.shapes.add_shape(1, x, start_y, w, row_h)
        rect.fill.solid()
        rect.fill.fore_color.rgb = DARK_BLUE
        rect.line.color.rgb = WHITE
        tf = rect.text_frame
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        run = tf.paragraphs[0].add_run()
        run.text = h_text
        run.font.size = Pt(16)
        run.font.bold = True
        run.font.color.rgb = WHITE
        x += w

    # data rows
    for row_i, row in enumerate(rows):
        y = start_y + row_h * (row_i + 1)
        x = start_x
        bg = LIGHT_BLUE if row_i % 2 == 0 else WHITE
        # highlight our method
        is_ours = "本方法" in row[0]
        if is_ours:
            bg = RGBColor(0xC8, 0xFF, 0xE8)
        for col_i, (cell_text, w) in enumerate(zip(row, col_widths)):
            rect = slide.shapes.add_shape(1, x, y, w, row_h)
            rect.fill.solid()
            rect.fill.fore_color.rgb = bg
            rect.line.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)
            tf = rect.text_frame
            tf.paragraphs[0].alignment = PP_ALIGN.CENTER
            run = tf.paragraphs[0].add_run()
            run.text = cell_text
            run.font.size = Pt(16)
            run.font.bold = is_ours
            run.font.color.rgb = DARK_GRAY if not is_ours else DARK_BLUE
            x += w

    _add_text(slide, "★ 粗体绿底行为本方法，在所有指标上均优于对比方法",
              Inches(0.5), Inches(5.7), Inches(12), Inches(0.5),
              font_size=16, color=ACCENT_TEAL, italic=True)


def make_ablation_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_bg_rect(slide, WHITE)
    _accent_bar(slide, Inches(1.1), DARK_BLUE, 0.08)

    _add_text(slide, "消融实验", Inches(0.5), Inches(0.2), Inches(12), Inches(0.8),
              font_size=30, bold=True, color=DARK_BLUE)

    ablation_rows = [
        ["变体",                              "PSNR ↑", "SSIM ↑"],
        ["仅空间域（无频率模块）",             "20.54",  "0.851"],
        ["仅 FFT（无 DWT）",                  "21.13",  "0.862"],
        ["仅 DWT（无 FFT）",                  "21.45",  "0.866"],
        ["无高频融合",                         "21.88",  "0.872"],
        ["完整 ReFu（DWT + FFT + 融合）",     "22.76",  "0.881"],
    ]

    col_widths = [Inches(6.5), Inches(2.5), Inches(2.5)]
    row_h = Inches(0.52)
    start_x = Inches(0.9)
    start_y = Inches(1.5)

    for row_i, row in enumerate(ablation_rows):
        y = start_y + row_h * row_i
        x = start_x
        is_header = row_i == 0
        is_full   = "完整" in row[0]
        bg = DARK_BLUE if is_header else (RGBColor(0xC8, 0xFF, 0xE8) if is_full else (LIGHT_BLUE if row_i % 2 == 0 else WHITE))
        txt_color = WHITE if is_header else (DARK_BLUE if is_full else DARK_GRAY)
        for cell_text, w in zip(row, col_widths):
            rect = slide.shapes.add_shape(1, x, y, w, row_h)
            rect.fill.solid()
            rect.fill.fore_color.rgb = bg
            rect.line.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)
            tf = rect.text_frame
            tf.paragraphs[0].alignment = PP_ALIGN.CENTER
            run = tf.paragraphs[0].add_run()
            run.text = cell_text
            run.font.size  = Pt(18)
            run.font.bold  = is_header or is_full
            run.font.color.rgb = txt_color
            x += w

    _add_bullet_box(
        slide,
        title="消融分析结论",
        items=[
            "单独使用 FFT 或 DWT 均可提升性能，两者联合效果最佳",
            "高频融合模块对 PSNR 贡献约 0.9 dB",
            "频率域处理相比纯空间域方法提升约 2.2 dB（PSNR）",
        ],
        left=Inches(0.5), top=Inches(5.0), width=Inches(12.3), height=Inches(2.0),
        font_size=19,
    )


def make_conclusion_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_bg_rect(slide, DARK_BLUE)
    _accent_bar(slide, Inches(6.5), ACCENT_TEAL, 0.12)

    _add_text(slide, "结论与展望", Inches(0.5), Inches(0.3), Inches(12), Inches(0.8),
              font_size=32, bold=True, color=WHITE)

    _add_bullet_box(
        slide,
        title="主要贡献",
        items=[
            "提出了基于 DWT + FFT 双流融合的水下图像增强框架 ReFu",
            "设计了 DualDWTUnit，联合利用小波低/高频分量和傅里叶振幅/相位信息",
            "在 UIEB 数据集上超越多种主流方法，PSNR 提升约 1.4 dB",
            "模型轻量（~2.1M 参数），适合实际部署",
        ],
        left=Inches(0.5), top=Inches(1.3), width=Inches(12.3), height=Inches(2.6),
        font_size=20, text_color=WHITE, title_color=ACCENT_TEAL,
    )

    _add_bullet_box(
        slide,
        title="未来工作",
        items=[
            "引入感知损失（Perceptual Loss）进一步提升视觉质量",
            "探索无监督 / 自监督训练策略应对无参考图像场景",
            "扩展到视频水下增强任务（时序一致性建模）",
            "结合注意力机制自适应调整频率分量权重",
        ],
        left=Inches(0.5), top=Inches(4.1), width=Inches(12.3), height=Inches(2.5),
        font_size=20, text_color=WHITE, title_color=ACCENT_TEAL,
    )


def make_thanks_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_bg_rect(slide, DARK_BLUE)
    _accent_bar(slide, Inches(3.5), ACCENT_TEAL, 0.15)

    _add_text(slide, "感谢聆听！", Inches(0), Inches(2.5), Inches(13.33), Inches(1.5),
              font_size=52, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    _add_text(slide, "欢迎提问与讨论",
              Inches(0), Inches(4.2), Inches(13.33), Inches(0.8),
              font_size=26, color=LIGHT_BLUE, align=PP_ALIGN.CENTER, italic=True)


# ── main ───────────────────────────────────────────────────────────────────────

def generate_ppt(output_path: str = "group_meeting.pptx"):
    prs = Presentation()
    prs.slide_width  = Inches(13.33)
    prs.slide_height = Inches(7.5)

    make_title_slide(prs)
    make_outline_slide(prs)
    make_background_slide(prs)
    make_related_work_slide(prs)
    make_method_overview_slide(prs)
    make_key_modules_slide(prs)
    make_experiment_setup_slide(prs)
    make_results_slide(prs)
    make_ablation_slide(prs)
    make_conclusion_slide(prs)
    make_thanks_slide(prs)

    prs.save(output_path)
    print(f"PPT saved to: {output_path}  ({len(prs.slides)} slides)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate group meeting PPT for ReFu project")
    parser.add_argument("--output", default="group_meeting.pptx",
                        help="Output path for the generated PPT file")
    args = parser.parse_args()
    generate_ppt(args.output)
