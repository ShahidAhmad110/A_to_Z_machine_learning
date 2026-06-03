import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

dataset = pd.read_csv('C:\\Users\\shahi\\Desktop\\Data\\Market_Basket_Optimisation.csv')
transactions = []
for i in range(0, 7501):
    transactions.append([str(dataset.values[i, j]) for j in range(0, 20)])

from apyori import apriori
rules = apriori(transactions = transactions, min_support = 0.003, min_confidence = 0.2,min_lift= 0.02, min_length= 2,max_length = 2)

results = list(rules)
print(results)

def inspect(results):
    lhs = [tuple(result[2][0][0]) for result in results]
    rhs = [tuple(result[2][0][1]) for result in results]
    support = [result[1] for result in results]
    confidence = [result[2][0][2] for result in results]
    lift = [result[2][0][3] for result in results]

    return list(zip(lhs, rhs, support, confidence, lift))

resultInDataFrame = pd.DataFrame(inspect(results),columns=['Lift Hand Side', 'Right Hand Side', 'Support', 'Confidence', 'Lift'])

print(resultInDataFrame)