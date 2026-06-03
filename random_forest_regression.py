import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

dataset = pd.read_csv('C:\\Users\\shahi\\Desktop\\Data\\Position_Salaries.csv')
x = dataset.iloc[:, 1:-1].values
y = dataset.iloc[:, -1].values


from sklearn.ensemble import RandomForestRegressor
regressor = RandomForestRegressor(n_estimators= 10 , random_state = 0)
regressor.fit(x , y)

regressor.predict([[6.5]])

x_grid = np.arange(x.min(), x.max(),0.1)
x_grid = x_grid.reshape((len(x_grid), 1))

plt.scatter(x ,y, color = 'red')
plt.plot(x_grid, regressor.predict(x_grid), color = 'blue')
plt.title('Random Forest Regressor')
plt.xlabel('Position level')
plt.ylabel('Salary')
plt.show()

from sklearn.metrics import r2_score
print(r2_score(y, regressor.predict(x)))