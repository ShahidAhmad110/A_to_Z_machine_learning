import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

dataset = pd.read_csv('C:\\Users\\shahi\\Desktop\\Data\\Market_Basket_Optimisation.csv')

transactions = []
for i in range(0,7501):
    transactions.append([str(dataset.values[i,j]) for j in range(0,20)])

from apyori import apriori
rules = apriori(transactions, min_support=0.001, min_confidence=0.2, min_lift=3, min_length=2, max_length=2)
results = list(rules)
print(results)


def inspect(results):
    lhs = [tuple(result[2][0][0])[0] for result in results]
    rhs = [tuple(result[2][0][1])[0] for result in results]
    supports = [result[2][0][2] for result in results]
    return list(zip(lhs, rhs, supports))

resultsInDataFrame = pd.DataFrame(inspect(results), columns = ['List hand Side', 'Right Hand Side', 'support'])
print(resultsInDataFrame)

resultsInDataFrame.nlargest(n = 10, columns=['support'])