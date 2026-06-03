import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

dataset = pd.read_csv('C:\\Users\\shahi\\Desktop\\Data\\Position_Salaries.csv')
x = dataset.iloc[:, 1:2].values
y = dataset.iloc[:, -1].values

lin_reg = LinearRegression()
lin_reg.fit(x, y)

pol_reg = PolynomialFeatures(degree=2)
x_poly = pol_reg.fit_transform(x)
pol_reg2 = LinearRegression()
pol_reg2.fit(x_poly, y)

plt.scatter(x, y , color = 'red')
plt.plot(x, lin_reg.predict(x), color = 'blue')
plt.title('Truth or Bluff (Linear Regression)')
plt.xlabel('Position level')
plt.ylabel('Salary')
plt.show()

# plt.scatter(x, y , color = 'red')
# plt.plot(x, pol_reg2.predict(pol_reg.fit_transform(x)), color = 'blue')
# plt.title('Truth or Bluff (Polynomial Regression)')
# plt.xlabel('Position level')
# plt.ylabel('Salary')
# plt.show()

x_grid = np.arange(x.min(), x.max(), 0.01)
x_grid = x_grid.reshape((len(x_grid), 1))
plt.scatter(x, y , color = 'red')
plt.plot(x, pol_reg2.predict(pol_reg.fit_transform(x)), color = 'blue')
plt.title('Truth or Bluff (Polynomial Regression)')
plt.xlabel('Position level')
plt.ylabel('Salary')
plt.show()

print(lin_reg.predict([[6.5]]))
print(pol_reg2.predict(pol_reg.fit_transform([[6.5]])))