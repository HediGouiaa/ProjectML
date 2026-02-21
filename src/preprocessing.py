import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
import seaborn as sns

df=pd.read_csv('D:\\projet_ml_retail\\data\\raw\\retail_customers_COMPLETE_CATEGORICAL.csv')

print(df.info())
df.describe()
print(df.isnull().sum())
corr=(df[['Recency','Frequency','MonetaryTotal','MonetaryAvg','AvgQuantityPerTransaction','CustomerTenureDays','PreferredDayOfWeek','PreferredHour','PreferredMonth','WeekendPurchaseRatio','AvgDaysBetweenPurchases','UniqueProducts','AvgProductsPerTransaction','UniqueCountries','ZeroPriceCount','CancelledTransactions','ReturnRatio','TotalTransactions','Age','Churn']].corr())

"""plt.figure(figsize=(12,8))
sns.heatmap(corr, annot=False, cmap="coolwarm") #to show the corr matrice 
plt.show()"""

"""df = df.drop(columns=['CustomerID'], inplace=False)
output_path = 'D:\\projet_ml_retail\\data\\raw\\retail_customers_COMPLETE_CATEGORICAL.csv'
try:
	df.to_csv(output_path, index=False)
	print(f"Processed CSV saved to: {output_path}")
except Exception as e:
	print(f"Failed to save processed CSV: {e}")"""
    
print(df.isnull().sum())




sns.heatmap(df.isnull(), cbar=False)
plt.show()