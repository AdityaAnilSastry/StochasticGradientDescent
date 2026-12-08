Stochastic Gradient Descent for Linear Regression
A simple implementation of Stochastic Gradient Descent (SGD) for
linear regression using NumPy.
Model
For (n) input features, the prediction is:

\(`\hat{y}`{=tex} = b + w_1x_1 + w_2x_2 + `\cdots `{=tex}+ w_nx_n\)

where (b) is the intercept and (w_i) are the coefficients.
How It Works
The model minimizes the squared error for one randomly selected training
sample at a time:

\(L = (y - `\hat{y}`{=tex})\^2\)

The gradients for the selected sample are:

\(`\frac{\partial L}{\partial b}`{=tex} = -2(y-`\hat{y}`{=tex})\)

\(`\frac{\partial L}{\partial w}`{=tex} = -2(y-`\hat{y}`{=tex})x\)

The parameters are updated immediately after each sample:
`\alpha `{=tex}`\frac{\partial L}{\partial b}`{=tex} \]

\[ w `\leftarrow `{=tex}w -
`\alpha `{=tex}`\frac{\partial L}{\partial w}`{=tex} \]

where (`\alpha`{=tex}) is the learning rate.

## Implementation Details

-   Initializes the intercept to `0` and coefficients to `1`.
-   Iterates over the dataset for the specified number of epochs.
-   Selects one random training row per update using
    `np.random.randint()`.
-   Calculates gradients using that single sample.
-   Updates the intercept and coefficients immediately.

**Note:** `np.random.randint()` samples with replacement. A sample may
be selected multiple times or not selected at all during an epoch. Thus,
this implementation does not guarantee that every training sample is
used exactly once per epoch.

## Usage

``` python
model = SGDRegressor(learning_rate=0.01, epochs=100)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

`X_train` contains the input features, while `y_train` contains the
corresponding target values.

## Technologies

-   Python
-   NumPy
