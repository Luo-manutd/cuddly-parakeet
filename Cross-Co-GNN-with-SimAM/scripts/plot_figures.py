import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 设置中文字体（Windows）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ---------- 图 6：跨站迁移热力图 ----------
sites = ['L1', 'L2', 'L3', 'L4']
raw = [0.677, 0.639, 0.532, 0.731]
cqr = [0.774, 0.775, 0.694, 0.789]
target = [0.8] * 4

matrix = np.array([
    [0.692, 0.566, 0.634, 0.667],
    [0.685, 0.611, 0.755, 0.656],
    [0.648, 0.541, 0.665, 0.632],
    [0.634, 0.548, 0.614, 0.603]
])
plt.figure(figsize=(7, 6))
sns.heatmap(matrix, annot=True, cmap='Blues_r', fmt='.3f', 
            xticklabels=sites, yticklabels=sites, cbar_kws={'label': 'RMSE'})
plt.xlabel('Target Site')
plt.ylabel('Source Site')
plt.title('Cross-Site Zero-shot Transfer (RMSE)')
plt.savefig('Fig6_CrossSite_Heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
