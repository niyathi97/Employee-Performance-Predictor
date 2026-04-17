import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned data
df = pd.read_csv('../data/cleaned_employee_data.csv')

# Style
sns.set(style="whitegrid")

# 1. Performance Score Distribution
plt.figure()
sns.histplot(df['Performance_Score'], bins=20)
plt.title("Performance Score Distribution")
plt.savefig('../outputs/performance_distribution.png')
plt.show()

# 2. Experience vs Performance
plt.figure()
sns.scatterplot(x='Experience', y='Performance_Score', data=df)
plt.title("Experience vs Performance")
plt.savefig('../outputs/experience_vs_performance.png')
plt.show()

# 3. Training Hours vs Performance
plt.figure()
sns.scatterplot(x='Training_Hours', y='Performance_Score', data=df)
plt.title("Training Hours vs Performance")
plt.savefig('../outputs/training_vs_performance.png')
plt.show()

# 4. Department vs Performance
plt.figure()
sns.boxplot(x='Department', y='Performance_Score', data=df)
plt.title("Department vs Performance")
plt.xticks(rotation=30)
plt.savefig('../outputs/department_performance.png')
plt.show()

# 5. Job Satisfaction vs Performance
plt.figure()
sns.boxplot(x='JobSatisfaction', y='Performance_Score', data=df)
plt.title("Job Satisfaction vs Performance")
plt.savefig('../outputs/satisfaction_performance.png')
plt.show()

print("EDA completed and graphs saved!")