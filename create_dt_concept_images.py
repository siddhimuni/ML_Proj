import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

print("Creating Decision Tree concept images...")

# ============================================================================
# IMAGE 1: Decision Tree Overview
# ============================================================================

fig, ax = plt.subplots(figsize=(12, 8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# Title
ax.text(5, 9.5, 'Decision Tree Structure', fontsize=18, fontweight='bold', ha='center')

# Root node
root = patches.FancyBboxPatch((4, 7.5), 2, 0.8, boxstyle="round,pad=0.1", 
                             edgecolor='black', facecolor='#667eea', linewidth=2)
ax.add_patch(root)
ax.text(5, 7.9, 'Capital-gain > $5000?', fontsize=11, ha='center', va='center', 
       color='white', fontweight='bold')

# Edges from root
ax.plot([4.3, 2.5], [7.5, 6], 'k-', linewidth=2)
ax.plot([5.7, 7.5], [7.5, 6], 'k-', linewidth=2)
ax.text(3.2, 6.9, 'Yes', fontsize=10, fontweight='bold', color='green')
ax.text(6.8, 6.9, 'No', fontsize=10, fontweight='bold', color='red')

# Left child (Decision node)
left_node = patches.FancyBboxPatch((1.5, 5.2), 2, 0.8, boxstyle="round,pad=0.1", 
                                  edgecolor='black', facecolor='#4facfe', linewidth=2)
ax.add_patch(left_node)
ax.text(2.5, 5.6, 'Education ≥ Bachelors?', fontsize=9, ha='center', va='center', fontweight='bold')

# Right child (Decision node)
right_node = patches.FancyBboxPatch((6.5, 5.2), 2, 0.8, boxstyle="round,pad=0.1", 
                                   edgecolor='black', facecolor='#4facfe', linewidth=2)
ax.add_patch(right_node)
ax.text(7.5, 5.6, 'Age > 35?', fontsize=9, ha='center', va='center', fontweight='bold')

# Edges to leaf nodes
ax.plot([1.8, 1], [5.2, 3.7], 'k-', linewidth=1.5)
ax.plot([3.2, 4], [5.2, 3.7], 'k-', linewidth=1.5)
ax.plot([6.8, 6], [5.2, 3.7], 'k-', linewidth=1.5)
ax.plot([8.2, 9], [5.2, 3.7], 'k-', linewidth=1.5)

# Leaf nodes
leaf1 = patches.FancyBboxPatch((0.3, 2.9), 1.4, 0.8, boxstyle="round,pad=0.1", 
                              edgecolor='black', facecolor='#90EE90', linewidth=2)
ax.add_patch(leaf1)
ax.text(1, 3.3, '>50K\n(85%)', fontsize=9, ha='center', va='center', fontweight='bold')

leaf2 = patches.FancyBboxPatch((3.3, 2.9), 1.4, 0.8, boxstyle="round,pad=0.1", 
                              edgecolor='black', facecolor='#FFB6C1', linewidth=2)
ax.add_patch(leaf2)
ax.text(4, 3.3, '≤50K\n(65%)', fontsize=9, ha='center', va='center', fontweight='bold')

leaf3 = patches.FancyBboxPatch((5.3, 2.9), 1.4, 0.8, boxstyle="round,pad=0.1", 
                              edgecolor='black', facecolor='#FFB6C1', linewidth=2)
ax.add_patch(leaf3)
ax.text(6, 3.3, '≤50K\n(78%)', fontsize=9, ha='center', va='center', fontweight='bold')

leaf4 = patches.FancyBboxPatch((8.3, 2.9), 1.4, 0.8, boxstyle="round,pad=0.1", 
                              edgecolor='black', facecolor='#90EE90', linewidth=2)
ax.add_patch(leaf4)
ax.text(9, 3.3, '>50K\n(52%)', fontsize=9, ha='center', va='center', fontweight='bold')

# Legend
ax.text(5, 2, 'Legend:', fontsize=11, fontweight='bold', ha='center')
ax.text(5, 1.5, 'Decision Node (asks question)', fontsize=9, ha='center', 
       bbox=dict(boxstyle='round', facecolor='#4facfe', alpha=0.7))
ax.text(5, 1, 'Leaf Node (makes prediction)', fontsize=9, ha='center', 
       bbox=dict(boxstyle='round', facecolor='#90EE90', alpha=0.7))
ax.text(5, 0.3, 'Each split chooses the feature that best separates the classes', 
       fontsize=10, ha='center', style='italic')

plt.tight_layout()
plt.savefig('images/dt_structure.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("✓ Created: dt_structure.png")

# ============================================================================
# IMAGE 2: GINI vs Entropy Example
# ============================================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 8))

# Example data
dataset = {
    'Total': 100,
    'Class_A': 70,  # ≤50K
    'Class_B': 30   # >50K
}

# Left split
left_split = {
    'Total': 60,
    'Class_A': 50,  # ≤50K
    'Class_B': 10   # >50K
}

# Right split
right_split = {
    'Total': 40,
    'Class_A': 20,  # ≤50K
    'Class_B': 20   # >50K
}

# Calculate GINI
def gini_impurity(class_a, class_b, total):
    p_a = class_a / total
    p_b = class_b / total
    return 1 - (p_a**2 + p_b**2)

# Calculate Entropy
def entropy(class_a, class_b, total):
    p_a = class_a / total if class_a > 0 else 0
    p_b = class_b / total if class_b > 0 else 0
    ent = 0
    if p_a > 0:
        ent -= p_a * np.log2(p_a)
    if p_b > 0:
        ent -= p_b * np.log2(p_b)
    return ent

# GINI calculations
gini_parent = gini_impurity(dataset['Class_A'], dataset['Class_B'], dataset['Total'])
gini_left = gini_impurity(left_split['Class_A'], left_split['Class_B'], left_split['Total'])
gini_right = gini_impurity(right_split['Class_A'], right_split['Class_B'], right_split['Total'])
gini_weighted = (left_split['Total']/dataset['Total']) * gini_left + (right_split['Total']/dataset['Total']) * gini_right
gini_gain = gini_parent - gini_weighted

# Entropy calculations
entropy_parent = entropy(dataset['Class_A'], dataset['Class_B'], dataset['Total'])
entropy_left = entropy(left_split['Class_A'], left_split['Class_B'], left_split['Total'])
entropy_right = entropy(right_split['Class_A'], right_split['Class_B'], right_split['Total'])
entropy_weighted = (left_split['Total']/dataset['Total']) * entropy_left + (right_split['Total']/dataset['Total']) * entropy_right
info_gain = entropy_parent - entropy_weighted

# GINI Panel
axes[0].axis('off')
axes[0].set_xlim(0, 10)
axes[0].set_ylim(0, 10)
axes[0].set_title('GINI Impurity & GINI Gain', fontsize=14, fontweight='bold', pad=20)

# Parent node
parent_box = patches.FancyBboxPatch((3.5, 8), 3, 1, boxstyle="round,pad=0.1", 
                                   edgecolor='black', facecolor='#FFE4B5', linewidth=2)
axes[0].add_patch(parent_box)
axes[0].text(5, 8.7, 'Parent Node', fontsize=11, ha='center', fontweight='bold')
axes[0].text(5, 8.3, f'70 ≤50K, 30 >50K', fontsize=9, ha='center')

# GINI formula and calculation
axes[0].text(5, 7.3, 'GINI = 1 - Σ(p²)', fontsize=11, ha='center', 
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
axes[0].text(5, 6.7, f'GINI = 1 - [(0.7)² + (0.3)²]', fontsize=10, ha='center')
axes[0].text(5, 6.3, f'GINI = 1 - [0.49 + 0.09] = 0.42', fontsize=10, ha='center', fontweight='bold')

# Arrow
axes[0].arrow(5, 6, 0, -0.5, head_width=0.2, head_length=0.1, fc='black', ec='black')
axes[0].text(5, 5.7, 'Split on: Age > 35', fontsize=10, ha='center', fontweight='bold', style='italic')

# Child nodes
left_box = patches.FancyBboxPatch((0.5, 4), 2, 0.8, boxstyle="round,pad=0.1", 
                                 edgecolor='black', facecolor='#90EE90', linewidth=2)
axes[0].add_patch(left_box)
axes[0].text(1.5, 4.5, 'Left Child', fontsize=9, ha='center', fontweight='bold')
axes[0].text(1.5, 4.1, '50 ≤50K, 10 >50K', fontsize=8, ha='center')

right_box = patches.FancyBboxPatch((7.5, 4), 2, 0.8, boxstyle="round,pad=0.1", 
                                  edgecolor='black', facecolor='#FFB6C1', linewidth=2)
axes[0].add_patch(right_box)
axes[0].text(8.5, 4.5, 'Right Child', fontsize=9, ha='center', fontweight='bold')
axes[0].text(8.5, 4.1, '20 ≤50K, 20 >50K', fontsize=8, ha='center')

# Calculations
axes[0].text(1.5, 3.3, f'GINI = {gini_left:.3f}', fontsize=9, ha='center', fontweight='bold')
axes[0].text(8.5, 3.3, f'GINI = {gini_right:.3f}', fontsize=9, ha='center', fontweight='bold')

# Weighted GINI
axes[0].text(5, 2.5, f'Weighted GINI = (60/100)×{gini_left:.3f} + (40/100)×{gini_right:.3f}', fontsize=9, ha='center')
axes[0].text(5, 2.1, f'Weighted GINI = {gini_weighted:.3f}', fontsize=10, ha='center', fontweight='bold')

# GINI Gain
axes[0].text(5, 1.4, 'GINI Gain = Parent GINI - Weighted GINI', fontsize=10, ha='center', 
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
axes[0].text(5, 0.8, f'GINI Gain = {gini_parent:.3f} - {gini_weighted:.3f} = {gini_gain:.3f}', 
            fontsize=11, ha='center', fontweight='bold', color='darkgreen')
axes[0].text(5, 0.2, 'Higher GINI Gain = Better Split', fontsize=9, ha='center', style='italic')

# Entropy Panel
axes[1].axis('off')
axes[1].set_xlim(0, 10)
axes[1].set_ylim(0, 10)
axes[1].set_title('Entropy & Information Gain', fontsize=14, fontweight='bold', pad=20)

# Parent node
parent_box2 = patches.FancyBboxPatch((3.5, 8), 3, 1, boxstyle="round,pad=0.1", 
                                    edgecolor='black', facecolor='#FFE4B5', linewidth=2)
axes[1].add_patch(parent_box2)
axes[1].text(5, 8.7, 'Parent Node', fontsize=11, ha='center', fontweight='bold')
axes[1].text(5, 8.3, f'70 ≤50K, 30 >50K', fontsize=9, ha='center')

# Entropy formula and calculation
axes[1].text(5, 7.3, 'Entropy = -Σ(p × log₂p)', fontsize=11, ha='center', 
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
axes[1].text(5, 6.7, f'H = -0.7×log₂(0.7) - 0.3×log₂(0.3)', fontsize=10, ha='center')
axes[1].text(5, 6.3, f'H = {entropy_parent:.3f}', fontsize=10, ha='center', fontweight='bold')

# Arrow
axes[1].arrow(5, 6, 0, -0.5, head_width=0.2, head_length=0.1, fc='black', ec='black')
axes[1].text(5, 5.7, 'Split on: Age > 35', fontsize=10, ha='center', fontweight='bold', style='italic')

# Child nodes
left_box2 = patches.FancyBboxPatch((0.5, 4), 2, 0.8, boxstyle="round,pad=0.1", 
                                  edgecolor='black', facecolor='#90EE90', linewidth=2)
axes[1].add_patch(left_box2)
axes[1].text(1.5, 4.5, 'Left Child', fontsize=9, ha='center', fontweight='bold')
axes[1].text(1.5, 4.1, '50 ≤50K, 10 >50K', fontsize=8, ha='center')

right_box2 = patches.FancyBboxPatch((7.5, 4), 2, 0.8, boxstyle="round,pad=0.1", 
                                   edgecolor='black', facecolor='#FFB6C1', linewidth=2)
axes[1].add_patch(right_box2)
axes[1].text(8.5, 4.5, 'Right Child', fontsize=9, ha='center', fontweight='bold')
axes[1].text(8.5, 4.1, '20 ≤50K, 20 >50K', fontsize=8, ha='center')

# Calculations
axes[1].text(1.5, 3.3, f'Entropy = {entropy_left:.3f}', fontsize=9, ha='center', fontweight='bold')
axes[1].text(8.5, 3.3, f'Entropy = {entropy_right:.3f}', fontsize=9, ha='center', fontweight='bold')

# Weighted Entropy
axes[1].text(5, 2.5, f'Weighted Entropy = (60/100)×{entropy_left:.3f} + (40/100)×{entropy_right:.3f}', fontsize=9, ha='center')
axes[1].text(5, 2.1, f'Weighted Entropy = {entropy_weighted:.3f}', fontsize=10, ha='center', fontweight='bold')

# Information Gain
axes[1].text(5, 1.4, 'Information Gain = Parent Entropy - Weighted Entropy', fontsize=10, ha='center', 
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
axes[1].text(5, 0.8, f'Info Gain = {entropy_parent:.3f} - {entropy_weighted:.3f} = {info_gain:.3f}', 
            fontsize=11, ha='center', fontweight='bold', color='darkblue')
axes[1].text(5, 0.2, 'Higher Info Gain = Better Split', fontsize=9, ha='center', style='italic')

plt.tight_layout()
plt.savefig('images/gini_entropy_example.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("✓ Created: gini_entropy_example.png")

print("\n✓ All Decision Tree concept images created!")
print("\nFiles created in images/ folder:")
print("  - dt_structure.png")
print("  - gini_entropy_example.png")