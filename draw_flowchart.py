import matplotlib.pyplot as plt
import matplotlib.patches as patches

fig, ax = plt.subplots(figsize=(6, 8), facecolor='white')
ax.axis('off')

box_width = 0.4
box_height = 0.1
x_center = 0.3

# Boxes
boxes = [
    ("Sensor Layer\n(Image Acquisition)", x_center, 0.85),
    ("Preprocessing Layer\n(U-2-Net & Augmentation)", x_center, 0.7),
    ("Feature Extraction\n(CNN + Color + Texture)", x_center, 0.55),
    ("Local Inference Layer\n(DRC Prediction)", x_center, 0.4),
    ("Communication Layer\n(Future FL)", x_center, 0.25)
]

for text, x, y in boxes:
    rect = patches.Rectangle((x - box_width/2, y - box_height/2), box_width, box_height, 
                             linewidth=1, edgecolor='white', facecolor='#1a1a1a')
    ax.add_patch(rect)
    ax.text(x, y, text, color='white', ha='center', va='center', fontsize=9, fontweight='bold')

# Aggregation Server
agg_x = 0.8
agg_y = 0.25
rect = patches.Rectangle((agg_x - box_width/2, agg_y - box_height/2), box_width, box_height, 
                         linewidth=1, edgecolor='white', facecolor='#1a1a1a')
ax.add_patch(rect)
ax.text(agg_x, agg_y, "Aggregation\nServer\n(Optional)", color='white', ha='center', va='center', fontsize=11, fontweight='bold')

# Vertical Arrows
for i in range(len(boxes)-1):
    start_y = boxes[i][2] - box_height/2
    end_y = boxes[i+1][2] + box_height/2
    ax.annotate('', xy=(x_center, end_y), xytext=(x_center, start_y),
                arrowprops=dict(arrowstyle="->", color='black', lw=1.5))

# Horizontal double arrow
start_x = x_center + box_width/2
end_x = agg_x - box_width/2
ax.annotate('', xy=(end_x, agg_y), xytext=(start_x, agg_y),
            arrowprops=dict(arrowstyle="<->", color='black', lw=1.5))

plt.savefig('E:/Internship/Model building/scope_flowchart.png', bbox_inches='tight', dpi=300)
