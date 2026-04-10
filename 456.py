import matplotlib.pyplot as plt
import matplotlib.patches as patches

def generate_fuzzy_logic_map():
    fig, ax = plt.subplots(figsize=(12, 8))
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 1. 绘制输入层 (256维融合特征)
    input_box = patches.Rectangle((0.05, 0.4), 0.1, 0.2, linewidth=2, edgecolor='#4E79A7', facecolor='#A0CBE8', alpha=0.8)
    ax.add_patch(input_box)
    ax.text(0.1, 0.5, '融合特征\n(256-D)', ha='center', va='center', fontweight='bold')

    # 2. 绘制 128 条自适应模糊规则块 (展示“汇聚”感)
    # 我们画 20 个代表性的方块，标注为 128 条规则
    rule_centers_y = [0.1 + i*0.04 for i in range(21)]
    for i, y in enumerate(rule_centers_y):
        color = '#F28E2B' if i != 10 else '#E15759'
        rule_box = patches.Rectangle((0.4, y), 0.05, 0.02, linewidth=1, edgecolor=color, facecolor=color, alpha=0.6)
        ax.add_patch(rule_box)
        # 连接线：从输入到规则
        ax.annotate('', xy=(0.4, y+0.01), xytext=(0.15, 0.5), arrowprops=dict(arrowstyle='-', color='gray', alpha=0.2))

    ax.text(0.425, 0.95, '128 条自适应模糊规则层', ha='center', fontweight='bold', color='#D37222')
    ax.text(0.425, 0.5, '...', fontsize=30, ha='center')

    # 3. 绘制汇聚层 (分类输出)
    output_box = patches.Rectangle((0.8, 0.4), 0.1, 0.2, linewidth=2, edgecolor='#59A14F', facecolor='#8CD17D', alpha=0.8)
    ax.add_patch(output_box)
    ax.text(0.85, 0.5, '故障诊断\n决策输出', ha='center', va='center', fontweight='bold')

    # 连接线：从规则到输出
    for y in rule_centers_y:
        ax.annotate('', xy=(0.8, 0.5), xytext=(0.45, y+0.01), arrowprops=dict(arrowstyle='->', color='gray', alpha=0.2))

    # 4. 设置美化
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    plt.axis('off')
    plt.title('自适应神经模糊推理层 (Neuro-Fuzzy Layer) 逻辑拓扑', fontsize=16, pad=20)
    plt.savefig('fuzzy_rules_blocks.png', dpi=300, bbox_inches='tight')
    print("✅ 128条规则汇聚图已生成：fuzzy_rules_blocks.png")

generate_fuzzy_logic_map()