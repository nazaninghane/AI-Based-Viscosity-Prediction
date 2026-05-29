import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt

np.random.seed(43)
n_samples = 100

nanoparticle = np.random.uniform(0, 10, n_samples)
shear_rate = np.random.uniform(50, 100, n_samples)

viscosity = 2 * nanoparticle - 0.2 * shear_rate + 100

df = pd.DataFrame({
    '%W nanoparticles': nanoparticle,
    'shear stress': shear_rate,
    'final viscosity': viscosity
})

X = df[['%W nanoparticles', 'shear stress']]
y = df['final viscosity']

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=43
)

model = RandomForestRegressor(
    n_estimators=150,
    random_state=43
)

model.fit(x_train, y_train)

y_predict = model.predict(x_test)

R2 = r2_score(y_test, y_predict)
MSE = mean_squared_error(y_test, y_predict)

print('R2 =', R2)
print('MSE =', MSE)

plt.figure(figsize=(8,8))
plt.scatter(y_test, y_predict, alpha=0.7)

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")

plt.title("Viscosity Prediction using Machine Learning")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.grid(True)
plt.show()