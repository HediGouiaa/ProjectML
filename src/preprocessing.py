from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import pandas as pd 

x = pd.read_csv("./data/raw/retail_customers_COMPLETE_CATEGORICAL.csv")
kmeans = KMeans(n_clusters=3, random_state=52)
kmeans.fit(X)

labels = kmeans.labels_

plt.scatter(X[:,0], X[:,1], c=labels)
plt.show()
