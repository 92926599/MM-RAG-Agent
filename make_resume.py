"""
生成 AI 工程师简历 Word 文件（紧凑两页版）
直接运行，会在当前目录生成 "AI_Engineer_Resume.docx"
"""

from docx import Document
from docx.shared import Pt, RGBColor, Cm, Inches, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.enum.table import WD_ALIGN_VERTICAL


# ============================
# 颜色配置
# ============================
PRIMARY = RGBColor(0x1F, 0x3A, 0x68)
ACCENT = RGBColor(0x4A, 0x90, 0xE2)
DARK = RGBColor(0x33, 0x33, 0x33)
LIGHT = RGBColor(0x77, 0x77, 0x77)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


# ============================
# 工具函数
# ============================
def set_cell_bg(cell, color_hex):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), color_hex)
    tc_pr.append(shd)


def set_paragraph_bg(paragraph, color_hex):
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), color_hex)
    p_pr.append(shd)


def no_border(cell):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_borders = OxmlElement('w:tcBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        b = OxmlElement(f'w:{edge}')
        b.set(qn('w:val'), 'nil')
        tc_borders.append(b)
    tc_pr.append(tc_borders)


def set_row_height(row, cm_val):
    tr_pr = row._tr.get_or_add_trPr()
    h = OxmlElement('w:trHeight')
    h.set(qn('w:val'), str(int(cm_val * 567)))
    h.set(qn('w:hRule'), 'atLeast')
    tr_pr.append(h)


def add_run(paragraph, text, size=10.5, bold=False, color=DARK, font='微软雅黑'):
    run = paragraph.add_run(text)
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    r = run._element
    r_pr = r.get_or_add_rPr()
    r_fonts = r_pr.find(qn('w:rFonts'))
    if r_fonts is None:
        r_fonts = OxmlElement('w:rFonts')
        r_pr.append(r_fonts)
    r_fonts.set(qn('w:eastAsia'), font)
    r_fonts.set(qn('w:hint'), 'eastAsia')
    return run


def add_heading(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(3)
    set_paragraph_bg(p, '1F3A68')
    p_pr = p._p.get_or_add_pPr()
    pbdr = OxmlElement('w:pBdr')
    left = OxmlElement('w:left')
    left.set(qn('w:val'), 'single')
    left.set(qn('w:sz'), '24')
    left.set(qn('w:space'), '4')
    left.set(qn('w:color'), '4A90E2')
    pbdr.append(left)
    p_pr.append(pbdr)
    add_run(p, '  ' + text, size=11.5, bold=True, color=WHITE)


def add_subheading(doc, left_text, right_text=''):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(1)
    tab_stops = p.paragraph_format.tab_stops
    tab_stops.add_tab_stop(Cm(16.5), WD_ALIGN_PARAGRAPH.RIGHT)
    add_run(p, left_text, size=11, bold=True, color=PRIMARY)
    if right_text:
        add_run(p, '\t' + right_text, size=9.5, color=LIGHT)


def add_label_para(doc, label, value):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.first_line_indent = Cm(0.7)
    add_run(p, label + '：', size=10, bold=True, color=PRIMARY)
    add_run(p, value, size=10)


def add_bullet(doc, text, bold_prefix=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.left_indent = Cm(0.4)
    add_run(p, '•  ', size=10, color=ACCENT, bold=True)
    if bold_prefix:
        add_run(p, bold_prefix, size=10, bold=True, color=PRIMARY)
    add_run(p, text, size=10)


# ============================
# 创建文档
# ============================
doc = Document()

# 页边距（更紧凑）
for section in doc.sections:
    section.top_margin = Cm(1.2)
    section.bottom_margin = Cm(1.2)
    section.left_margin = Cm(1.8)
    section.right_margin = Cm(1.8)

# 默认样式
style = doc.styles['Normal']
style.font.name = '微软雅黑'
style.font.size = Pt(10)
style.font.color.rgb = DARK
style.paragraph_format.space_after = Pt(0)
style.paragraph_format.line_spacing = 1.15

# 在 Normal 样式层面关掉拼音指南（ruby）
def disable_ruby_in_style(style):
    r_pr = style.element.get_or_add_rPr()
    # 移除已有的 ruby 节点
    for ruby in r_pr.findall(qn('w:ruby')):
        r_pr.remove(ruby)
    # 移除 noProof 等
    for tag in ('w:noProof',):
        for el in r_pr.findall(qn(tag)):
            r_pr.remove(el)

disable_ruby_in_style(style)

# 在文档设置里关掉
settings = doc.settings.element
# 加上 noPunctuationKerning / 兼容设置
for tag in ('w:noPunctuationKerning',):
    el = OxmlElement(tag)
    settings.append(el)


# ============================
# 顶部：左侧信息 + 右侧照片（紧凑版）
# ============================
header_table = doc.add_table(rows=1, cols=2)
header_table.autofit = False
header_table.columns[0].width = Cm(14)
header_table.columns[1].width = Cm(3.2)

info_cell = header_table.cell(0, 0)
photo_cell = header_table.cell(0, 1)
info_cell.width = Cm(14)
photo_cell.width = Cm(3.2)
no_border(info_cell)
no_border(photo_cell)

# 设定行高，让左右等高
set_row_height(header_table.rows[0], 4.8)

# ----- 左侧：姓名 + 求职意向 + 信息 -----
# 姓名（更大更醒目）
name_p = info_cell.paragraphs[0]
name_p.paragraph_format.space_after = Pt(2)
add_run(name_p, 'XX', size=20, bold=True, color=PRIMARY)

# 求职意向（一行）
intent_p = info_cell.add_paragraph()
intent_p.paragraph_format.space_after = Pt(3)
add_run(intent_p, '求职意向：', size=10.5, bold=True, color=PRIMARY)
add_run(intent_p, 'AI 工程师（NLP / 多模态 / RAG 方向）', size=10.5, bold=True, color=ACCENT)

# 分隔线
sep_p = info_cell.add_paragraph()
sep_p.paragraph_format.space_after = Pt(2)
p_pr = sep_p._p.get_or_add_pPr()
pbdr = OxmlElement('w:pBdr')
bottom = OxmlElement('w:bottom')
bottom.set(qn('w:val'), 'single')
bottom.set(qn('w:sz'), '8')
bottom.set(qn('w:space'), '1')
bottom.set(qn('w:color'), '4A90E2')
pbdr.append(bottom)
p_pr.append(pbdr)

# 基本信息：3 行 × 4 列（紧凑）
info_table = info_cell.add_table(rows=3, cols=4)
info_table.autofit = False
widths = [Cm(2), Cm(4.5), Cm(2), Cm(5.5)]
for i, w in enumerate(widths):
    info_table.columns[i].width = w

info_items = [
    ('姓    名：', 'XX',          '民    族：', '汉族'),
    ('出生年月：', '19XX.XX',     '政治面貌：', '共青团员'),
    ('身    高：', 'XXX cm',      '居住地址：', '四川省绵阳市'),
]
for row_idx, (l1, v1, l2, v2) in enumerate(info_items):
    cells = info_table.rows[row_idx].cells
    for col_idx, (txt, is_label) in enumerate([(l1, True), (v1, False), (l2, True), (v2, False)]):
        cell = cells[col_idx]
        cell.width = widths[col_idx]
        no_border(cell)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        if is_label:
            add_run(p, txt, size=9.5, bold=True, color=PRIMARY)
        else:
            add_run(p, txt, size=9.5, color=DARK)

# 第二组：联系方式 + 毕业信息（两列三行）
contact_table = info_cell.add_table(rows=2, cols=4)
contact_table.autofit = False
widths2 = [Cm(2), Cm(5), Cm(2), Cm(5)]
for i, w in enumerate(widths2):
    contact_table.columns[i].width = w

contact_items = [
    ('联系电话：', 'XXX-XXXX-XXXX', '邮    箱：', 'xx@xx.com'),
    ('毕业院校：', '西南科技大学', '学    历：', '硕士'),
]
for row_idx, (l1, v1, l2, v2) in enumerate(contact_items):
    cells = contact_table.rows[row_idx].cells
    for col_idx, (txt, is_label) in enumerate([(l1, True), (v1, False), (l2, True), (v2, False)]):
        cell = cells[col_idx]
        cell.width = widths2[col_idx]
        no_border(cell)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        if is_label:
            add_run(p, txt, size=9.5, bold=True, color=PRIMARY)
        else:
            add_run(p, txt, size=9.5, color=DARK)


# ----- 右侧：照片（垂直居中）-----
photo_cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
photo_p = photo_cell.paragraphs[0]
photo_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
photo_p.paragraph_format.space_before = Pt(0)
photo_p.paragraph_format.space_after = Pt(0)

import os
photo_path = 'photo.jpg'
if os.path.exists(photo_path):
    run = photo_p.add_run()
    run.add_picture(photo_path, width=Cm(2.8))
else:
    add_run(photo_p, '【贴照片】\n1寸/2寸', size=9, color=LIGHT, bold=True)


# 顶部细线
sep2 = doc.add_paragraph()
sep2.paragraph_format.space_before = Pt(2)
sep2.paragraph_format.space_after = Pt(2)
p_pr = sep2._p.get_or_add_pPr()
pbdr = OxmlElement('w:pBdr')
bottom = OxmlElement('w:bottom')
bottom.set(qn('w:val'), 'single')
bottom.set(qn('w:sz'), '8')
bottom.set(qn('w:space'), '1')
bottom.set(qn('w:color'), '1F3A68')
pbdr.append(bottom)
p_pr.append(pbdr)


# ============================
# 教育背景
# ============================
add_heading(doc, '教育背景')

add_subheading(doc, '西南科技大学    新一代电子信息技术（硕士）', '2024.09 - 2027.06')
add_label_para(doc, '研究方向', '深度学习、目标检测、计算机视觉')
add_label_para(doc, '主修课程', '深度学习、计算机视觉、图像处理、信号与系统、模式识别')

add_subheading(doc, '西南科技大学    物联网工程（本科）', '2020.09 - 2024.06')
add_label_para(doc, '主修课程', '模拟电子技术、数字电子技术、Python 程序设计、C/C++、嵌入式系统设计')


# ============================
# 项目经历
# ============================
add_heading(doc, '项目经历')

# ===== 项目 1：MM-RAG-Agent =====
add_subheading(doc, '◆ MM-RAG-Agent：企业内部知识库智能问答系统', '2026.08 - 2026.09')
add_label_para(doc, '项目背景', '针对企业内部文档分散、员工检索低效、客服重复答疑成本高的问题，构建支持文字+图片混合输入的多模态智能问答系统。员工可上传截图提问，系统自动调用视觉模型理解图片，并基于 RAG 检索返回准确回答。')
add_label_para(doc, '项目职责', '负责整体架构设计、核心模块开发与模型集成，独立完成从需求分析到上线测试的全流程')
add_bullet(doc, '设计模块化架构：document / splitter / vector_store / agent / vision 六大模块解耦')
add_bullet(doc, '搭建 RAG 流水线：文档解析 → 文本切分(500字/段) → BGE 中文 Embedding → Chroma 向量存储')
add_bullet(doc, '集成 LangChain 1.x Agent：让 LLM 自主决定是否调用 document_search 工具检索，降低无效调用')
add_bullet(doc, '实现多模态输入：自动识别图片路径 → 调用 Qwen-VL 视觉模型生成描述 → 融合进 RAG 检索', bold_prefix='多模态：')
add_bullet(doc, 'DeepSeek 负责文字推理，Qwen-VL 负责视觉理解，按需调度', bold_prefix='双模型协作：')
add_label_para(doc, '技术栈', 'Python · LangChain 1.x · Chroma · HuggingFace BGE · DashScope Qwen-VL · DeepSeek API')
add_label_para(doc, '项目业绩', '检索响应 <3s，支持 PDF / Docx / Txt / Png / Jpg 多格式；模块化设计支持后续扩展任意工具')


# ===== 项目 2：多模态家庭智能中控 =====
add_subheading(doc, '◆ 基于 NPU 量化的多模态家庭智能中控系统', '2025.10 - 2026.08')
add_label_para(doc, '项目背景', '基于国产瑞芯微 RV1126B，集成双毫米波雷达、摄像头、环境传感器与离线语音，构建端侧"感知—融合—决策—执行"闭环，解决芯片依赖进口、云端延迟高、隐私易泄露等痛点。')
add_label_para(doc, '项目职责', '负责 NPU 模型部署、多模态融合算法设计与系统架构搭建，协同硬件团队完成整机联调测试')
add_bullet(doc, '完成 YOLOv8 INT8 量化与 RKNPU 部署，利用 RGA 硬件加速预处理（<2ms），推理延迟约 20ms')
add_bullet(doc, '设计双雷达（LD2410B+LD2450）与视觉融合决策算法，实现自适应权重与行为状态机联动')
add_bullet(doc, '集成 Vosk 离线语音唤醒与识别，负责系统架构设计与全部技术文档撰写')
add_label_para(doc, '项目业绩', '端到端帧率 20-30fps，融合延迟 <5ms；通过雷达门控及动态功耗策略节省约 60% 无效算力')


# ===== 项目 3：机场视觉分析 =====
add_subheading(doc, '◆ 机场视觉智能分析与监控系统', '2024.07 - 2025.12')
add_label_para(doc, '项目背景', '与民航物流公司合作，基于机场现有海康威视监控平台与边缘计算设备，对行李运输过程进行全自动化视觉监控与异常检测，替代人工巡检。')
add_label_para(doc, '项目职责', '负责 RTSP 视频流处理、YOLOv8 模型训练与端侧部署，撰写开发及维护文档')
add_bullet(doc, '基于 DeepStream SDK 二次开发，完成 RTSP 视频流拉取与编解码')
add_bullet(doc, '完成 YOLOv8 行李检测模型训练、INT8 量化及 TensorRT 部署')
add_bullet(doc, '实现入侵检测、行李分类 / 朝向 / 掉落检测等业务功能')
add_label_para(doc, '项目业绩', '成功落地 Jetson 平台部署，实现行李运输全流程实时监控与异常报警')


# ============================
# 技能清单
# ============================
add_heading(doc, '技能清单')

skill_table = doc.add_table(rows=1, cols=2)
skill_table.autofit = False
skill_table.columns[0].width = Cm(8.5)
skill_table.columns[1].width = Cm(8.5)
c1 = skill_table.cell(0, 0)
c2 = skill_table.cell(0, 1)
c1.width = Cm(8.5)
c2.width = Cm(8.5)

items_left = [
    ('编程语言', 'C/C++、Python、SQL'),
    ('AI / NLP 框架', 'PyTorch、HuggingFace、LangChain 1.x'),
    ('大模型应用', 'DeepSeek、Qwen-VL、Chroma、BGE 中文 Embedding'),
    ('传统视觉', 'YOLOv8（训练/量化/部署）、OpenCV、Halcon'),
]
items_right = [
    ('端侧部署', 'Jetson（TensorRT/DeepStream）、RV1126B（RKNPU/RGA）'),
    ('工程化', 'Linux、CMake、Git、Docker（基础）'),
    ('英语能力', 'CET-6，可熟练阅读英文技术文档与论文'),
    ('科研成果', '软著 2 项、专利 1 项、EI 期刊论文 1 篇'),
]

for i, (label, val) in enumerate(items_left):
    p = c1.paragraphs[0] if i == 0 else c1.add_paragraph()
    p.paragraph_format.space_after = Pt(1)
    add_run(p, label + '：', size=10, bold=True, color=PRIMARY)
    add_run(p, val, size=10)

for i, (label, val) in enumerate(items_right):
    p = c2.paragraphs[0] if i == 0 else c2.add_paragraph()
    p.paragraph_format.space_after = Pt(1)
    add_run(p, label + '：', size=10, bold=True, color=PRIMARY)
    add_run(p, val, size=10)


# ============================
# 荣誉奖项
# ============================
add_heading(doc, '荣誉奖项')

add_bullet(doc, '中国研究生电子设计竞赛：西南赛区 2024 年三等奖、2025 年二等奖、2026 年三等奖')
add_bullet(doc, '全国大学生嵌入式芯片与系统设计竞赛 2026 年西南赛区二等奖')
add_bullet(doc, '2025 年研究生学业奖学金三等奖')
add_bullet(doc, '授权软著两项、实质审查阶段专利一项、EI 期刊论文一篇')


# ============================
# 自我评价
# ============================
add_heading(doc, '自我评价')

eval_p = doc.add_paragraph()
eval_p.paragraph_format.first_line_indent = Cm(0.7)
eval_p.paragraph_format.space_after = Pt(1)
add_run(eval_p, '具备 ', size=10)
add_run(eval_p, 'YOLO 系列算法从训练、量化到端侧部署的完整工程经验', size=10, bold=True, color=PRIMARY)
add_run(eval_p, '，熟悉 ', size=10)
add_run(eval_p, 'LangChain Agent、RAG 检索增强、多模态大模型应用', size=10, bold=True, color=PRIMARY)
add_run(eval_p, '等主流 AI 工程范式；深入掌握 ', size=10)
add_run(eval_p, 'Jetson（TensorRT/DeepStream）与瑞芯微 RV1126B（RKNPU/RGA）', size=10, bold=True, color=PRIMARY)
add_run(eval_p, '等异构边缘计算平台的 AI 部署与优化，善于在受限资源设备上完成高效落地。具备优秀的沟通协作能力，思维严谨，责任心强，乐于钻研前沿技术。', size=10)


# ============================
# 保存
# ============================
output = 'AI_Engineer_Resume_v3.docx'
doc.save(output)
