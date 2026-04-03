import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# Load data
df = pd.read_csv('data/clean/adult_census_cleaned.csv')

# Select numeric features
numeric_features = ['age', 'fnlwgt', 'education-num', 'capital-gain', 
                   'capital-loss', 'hours-per-week']
df_numeric = df[numeric_features].copy()

print("Creating PCA and Clustering before/after images...")
print("=" * 60)

# ============================================================================
# PART 1: PCA BEFORE/AFTER NORMALIZATION (already created, but recreating)
# ============================================================================

# BEFORE NORMALIZATION
fig, ax = plt.subplots(figsize=(12, 6))
ax.axis('tight')
ax.axis('off')

table_data_before = df_numeric.head(10).values
col_labels = df_numeric.columns.tolist()
row_labels = [f'Row {i}' for i in range(10)]

table = ax.table(cellText=table_data_before, 
                colLabels=col_labels,
                rowLabels=row_labels,
                cellLoc='center',
                loc='center',
                colWidths=[0.12] * len(col_labels))

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

for i in range(len(col_labels)):
    table[(0, i)].set_facecolor('#667eea')
    table[(0, i)].set_text_props(weight='bold', color='white')

for i in range(1, 11):
    table[(i, -1)].set_facecolor('#f0f0f0')
    table[(i, -1)].set_text_props(weight='bold')

plt.title('Data BEFORE Normalization\n(Notice vastly different scales: fnlwgt in tens of thousands, education-num 0-16)', 
         fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('screenshots/pca_before_normalization.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('screenshots/clustering_before_normalization.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("✓ Created: pca_before_normalization.png")
print("✓ Created: clustering_before_normalization.png")

# AFTER NORMALIZATION
scaler = StandardScaler()
df_normalized = scaler.fit_transform(df_numeric)
df_normalized_display = pd.DataFrame(df_normalized, columns=numeric_features)

fig, ax = plt.subplots(figsize=(12, 6))
ax.axis('tight')
ax.axis('off')

table_data_after = df_normalized_display.head(10).round(4).values
table = ax.table(cellText=table_data_after, 
                colLabels=col_labels,
                rowLabels=row_labels,
                cellLoc='center',
                loc='center',
                colWidths=[0.12] * len(col_labels))

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

for i in range(len(col_labels)):
    table[(0, i)].set_facecolor('#764ba2')
    table[(0, i)].set_text_props(weight='bold', color='white')

for i in range(1, 11):
    table[(i, -1)].set_facecolor('#f0f0f0')
    table[(i, -1)].set_text_props(weight='bold')

plt.title('Data AFTER Normalization (StandardScaler)\n(All features now have mean≈0, std≈1)', 
         fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('screenshots/pca_after_normalization.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('screenshots/clustering_after_normalization.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("✓ Created: pca_after_normalization.png")
print("✓ Created: clustering_after_normalization.png")

# ============================================================================
# PART 2: PCA TRANSFORMATION RESULTS
# ============================================================================

# Apply PCA with 2 components
pca_2d = PCA(n_components=2)
pca_result_2d = pca_2d.fit_transform(df_normalized)
df_pca_2d = pd.DataFrame(pca_result_2d, columns=['PC1', 'PC2'])

# Create table for 2D PCA result
fig, ax = plt.subplots(figsize=(8, 6))
ax.axis('tight')
ax.axis('off')

table_data_pca2d = df_pca_2d.head(10).round(4).values
col_labels_2d = ['PC1', 'PC2']
table = ax.table(cellText=table_data_pca2d, 
                colLabels=col_labels_2d,
                rowLabels=row_labels,
                cellLoc='center',
                loc='center',
                colWidths=[0.2] * len(col_labels_2d))

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

for i in range(len(col_labels_2d)):
    table[(0, i)].set_facecolor('#4facfe')
    table[(0, i)].set_text_props(weight='bold', color='white')

for i in range(1, 11):
    table[(i, -1)].set_facecolor('#f0f0f0')
    table[(i, -1)].set_text_props(weight='bold')

variance_2d = pca_2d.explained_variance_ratio_.sum()
plt.title(f'AFTER PCA: 2D Transformation\n(Reduced from 6 features to 2 principal components, retaining {variance_2d*100:.2f}% variance)', 
         fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('screenshots/pca_result_2d.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("✓ Created: pca_result_2d.png")

# Apply PCA with 3 components
pca_3d = PCA(n_components=3)
pca_result_3d = pca_3d.fit_transform(df_normalized)
df_pca_3d = pd.DataFrame(pca_result_3d, columns=['PC1', 'PC2', 'PC3'])

# Create table for 3D PCA result
fig, ax = plt.subplots(figsize=(9, 6))
ax.axis('tight')
ax.axis('off')

table_data_pca3d = df_pca_3d.head(10).round(4).values
col_labels_3d = ['PC1', 'PC2', 'PC3']
table = ax.table(cellText=table_data_pca3d, 
                colLabels=col_labels_3d,
                rowLabels=row_labels,
                cellLoc='center',
                loc='center',
                colWidths=[0.15] * len(col_labels_3d))

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

for i in range(len(col_labels_3d)):
    table[(0, i)].set_facecolor('#00f2fe')
    table[(0, i)].set_text_props(weight='bold', color='white')

for i in range(1, 11):
    table[(i, -1)].set_facecolor('#f0f0f0')
    table[(i, -1)].set_text_props(weight='bold')

variance_3d = pca_3d.explained_variance_ratio_.sum()
plt.title(f'AFTER PCA: 3D Transformation\n(Reduced from 6 features to 3 principal components, retaining {variance_3d*100:.2f}% variance)', 
         fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('screenshots/pca_result_3d.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("✓ Created: pca_result_3d.png")

# ============================================================================
# PART 3: CLUSTERING BEFORE/AFTER
# ============================================================================

# BEFORE Clustering (just PCA data, no cluster labels)
fig, ax = plt.subplots(figsize=(9, 6))
ax.axis('tight')
ax.axis('off')

table_data_before_cluster = df_pca_3d.head(10).round(4).values
table = ax.table(cellText=table_data_before_cluster, 
                colLabels=col_labels_3d,
                rowLabels=row_labels,
                cellLoc='center',
                loc='center',
                colWidths=[0.15] * len(col_labels_3d))

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

for i in range(len(col_labels_3d)):
    table[(0, i)].set_facecolor('#667eea')
    table[(0, i)].set_text_props(weight='bold', color='white')

for i in range(1, 11):
    table[(i, -1)].set_facecolor('#f0f0f0')
    table[(i, -1)].set_text_props(weight='bold')

plt.title('BEFORE Clustering\n(PCA-reduced data without cluster assignments)', 
         fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('screenshots/clustering_before.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("✓ Created: clustering_before.png")

# AFTER Clustering (with cluster labels from KMeans K=5)
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(pca_result_3d)

# Add cluster column
df_after_cluster = df_pca_3d.copy()
df_after_cluster['Cluster'] = cluster_labels

# Create table
fig, ax = plt.subplots(figsize=(10, 6))
ax.axis('tight')
ax.axis('off')

table_data_after_cluster = df_after_cluster.head(10).values
# Round the PC values but keep cluster as int
table_data_display = []
for row in table_data_after_cluster:
    display_row = [f'{row[0]:.4f}', f'{row[1]:.4f}', f'{row[2]:.4f}', int(row[3])]
    table_data_display.append(display_row)

col_labels_cluster = ['PC1', 'PC2', 'PC3', 'Cluster']
table = ax.table(cellText=table_data_display, 
                colLabels=col_labels_cluster,
                rowLabels=row_labels,
                cellLoc='center',
                loc='center',
                colWidths=[0.12] * len(col_labels_cluster))

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

for i in range(len(col_labels_cluster)):
    table[(0, i)].set_facecolor('#764ba2')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Highlight cluster column
for i in range(1, 11):
    table[(i, -1)].set_facecolor('#f0f0f0')
    table[(i, -1)].set_text_props(weight='bold')
    table[(i, 3)].set_facecolor('#fff9c4')  # Yellow highlight for cluster column

plt.title('AFTER Clustering (KMeans K=5)\n(Same data WITH cluster assignments - notice new "Cluster" column)', 
         fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('screenshots/clustering_after.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("✓ Created: clustering_after.png")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 60)
print("✓ ALL IMAGES CREATED SUCCESSFULLY!")
print("=" * 60)
print("\nPCA TAB Images:")
print("  1. pca_before_normalization.png - Original 6 features with different scales")
print("  2. pca_after_normalization.png - Normalized 6 features (mean=0, std=1)")
print("  3. pca_result_2d.png - After PCA transformation to 2D (PC1, PC2)")
print("  4. pca_result_3d.png - After PCA transformation to 3D (PC1, PC2, PC3)")
print("\nClustering TAB Images:")
print("  5. clustering_before_normalization.png - Original features before normalization")
print("  6. clustering_after_normalization.png - Normalized features")
print("  7. clustering_before.png - PCA-reduced data WITHOUT cluster labels")
print("  8. clustering_after.png - PCA-reduced data WITH cluster labels")
print("\nAll files saved in: screenshots/")
print("=" * 60)