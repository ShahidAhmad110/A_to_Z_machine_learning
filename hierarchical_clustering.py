import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


dataset = pd.read_csv('C:\\Users\\shahi\\Desktop\\Data\\Mall_Customers.csv')
x = dataset.iloc[:, [3,4]].values


import scipy.cluster.hierarchy as sch
dendrogram = sch.dendrogram(sch.linkage (x, method = 'ward'))
plt.title('Dendrogram')
plt.xlabel('Customer')
plt.ylabel('Euclidean Distance')
plt.show()

from sklearn.cluster import AgglomerativeClustering
ch = AgglomerativeClustering(n_clusters= 5, metric='euclidean', linkage='ward')
y_ch = ch.fit_predict(x)

plt.scatter(x[y_ch == 0, 0], x[y_ch == 0, 1], s = 100, c = 'red', label = 'Cluster 1')
plt.scatter(x[y_ch == 1, 0], x[y_ch == 1, 1], s = 100, c = 'blue', label = 'Cluster 2')
plt.scatter(x[y_ch == 2, 0], x[y_ch == 2, 1], s = 100, c = 'green', label = 'Cluster 3')
plt.scatter(x[y_ch == 3, 0], x[y_ch == 3, 1], s = 100, c = 'yellow', label = 'Cluster 4')
plt.scatter(x[y_ch == 4, 0], x[y_ch == 4, 1], s = 100, c = 'cyan', label = 'Cluster 5')
plt.title('Clusters of customers')
plt.title('Agglomerative Clustering')
plt.xlabel('Customer')
plt.ylabel('Euclidean Distance')
plt.legend()
plt.show()