
# Stochastic Gradient Descent for Linear Regression

A simple implementation of **Stochastic Gradient Descent (SGD)** for linear regression using NumPy.

## Model

For `n` input features, the prediction is:

$$
\hat{y} = b + w_1x_1 + w_2x_2 + \cdots + w_nx_n
$$

where `b` is the intercept and `w_i` are the model coefficients.

## How It Works

SGD minimizes the squared error for **one randomly selected training sample at a time**.

The loss for one sample is:

$$
L = (y - \hat{y})^2
$$

The gradients are:

$$
\frac{\partial L}{\partial b} = -2(y-\hat{y})
$$

$$
\frac{\partial L}{\partial w} = -2(y-\hat{y})x
$$

The parameters are updated after each sample:

$$
b \leftarrow b - \alpha \frac{\partial L}{\partial b}
$$

$$
w \leftarrow w - \alpha \frac{\partial L}{\partial w}
$$

where `alpha` is the learning rate.

## Implementation

- Initializes the intercept to `0` and coefficients to `1`.
- Iterates through the dataset for the specified number of epochs.
- Randomly selects one training row per update using `np.random.randint()`.
- Calculates gradients using that single sample.
- Updates the intercept and coefficients immediately.

**Note:** `np.random.randint()` samples with replacement. A sample may be selected more than once, or not selected at all, during an epoch. Therefore, this implementation does not guarantee that every training sample is used exactly once per epoch.

## Usage

```python
model = SGDRegressor(learning_rate=0.01, epochs=100)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

`X_train` contains the input features, and `y_train` contains the corresponding target values.

## Requirements

- Python
- NumPy
