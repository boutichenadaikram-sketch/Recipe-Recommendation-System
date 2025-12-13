import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

df = pd.read_csv("rmse_results.csv")

# Heatmap
pivot = df.pivot(index="maxIter", columns="regParam", values="rmse")
plt.figure(figsize=(8, 6))
sns.heatmap(pivot, annot=True, fmt=".4f", cmap="mako", cbar_kws={"label": "RMSE"})
plt.title("ALS RMSE Heatmap")
plt.xlabel("regParam")
plt.ylabel("maxIter")
plt.tight_layout()
plt.show()

# 3D Scatter Plot
fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(df['maxIter'], df['regParam'], df['rmse'], c=df['rmse'], cmap='viridis', s=50)
ax.set_xlabel('MaxIter')
ax.set_ylabel('RegParam')
ax.set_zlabel('RMSE')
ax.set_title('3D Scatter Plot of RMSE')
plt.show()

# Boxplot
plt.figure(figsize=(8,6))
sns.boxplot(x='maxIter', y='rmse', data=df)
plt.title('RMSE Distribution for Different MaxIter Values')
plt.xlabel('Max Iterations')
plt.ylabel('RMSE')
plt.show()









