# 📉 AR(1) Estimation via Gradient Descent — Eurozone, USA & China
 
> **M1 Économétrie-Statistiques — Université Paris 1 Panthéon-Sorbonne**  
> *Arnaud Buccafurri*
 
---
 
## 📌 Overview
 
This project implements **from scratch** an AR(1) autoregressive model estimated by **gradient descent**, without using any econometric or machine learning library for the estimation itself.
 
The model is applied to three macroeconomic time series:
- 🇪🇺 **Eurozone**
- 🇺🇸 **USA**
- 🇨🇳 **China**
 
The goal is to estimate the parameters `(ρ, b)` of the following AR(1) equation:
 
$$y_t = \rho \cdot y_{t-1} + b + \varepsilon_t$$
 
by minimizing the **Mean Squared Error (MSE)** cost function through iterative gradient descent.
 
---
 
## 📂 Project Structure
 
```
AR1_Gradient_Descent/
│
├── main.py        # Full pipeline: data loading, gradient descent, AR(1) estimation
├── Data.csv       # Input dataset (Eurozone, USA, China time series)
└── README.md
```
 
---
 
## ⚙️ Requirements
 
```bash
pip install numpy pandas matplotlib
```
 
---
 
## 🧮 Mathematical Framework
 
### AR(1) Model
 
$$y_t = a \cdot y_{t-1} + b + \varepsilon_t$$
 
where `a = ρ` is the autoregressive coefficient and `b` is the intercept.
 
### Cost Function (MSE)
 
$$J(a, b) = \frac{1}{2n} \sum_{t=1}^{n} \left( a \cdot y_{t-1} + b - y_t \right)^2$$
 
### Partial Derivatives
 
$$\frac{\partial J}{\partial a} = \frac{1}{n} \sum_{t=1}^{n} y_{t-1} \cdot \left( a \cdot y_{t-1} + b - y_t \right)$$
 
$$\frac{\partial J}{\partial b} = \frac{1}{n} \sum_{t=1}^{n} \left( a \cdot y_{t-1} + b - y_t \right)$$
 
### Gradient Descent Update Rule
 
At each iteration `i`:
 
$$a_{i+1} = a_i - \alpha \cdot \frac{\partial J}{\partial a}(a_i, b_i)$$
 
$$b_{i+1} = b_i - \alpha \cdot \frac{\partial J}{\partial b}(a_i, b_i)$$
 
Convergence is reached when:
 
$$\left| J(a_i, b_i) - J(a_{i-1}, b_{i-1}) \right| < \varepsilon$$
 
---
 
## 🔁 Algorithm
 
```python
def descenter_gradient(y, epsilon, alpha):
    """
    Estimates AR(1) parameters (a, b) by gradient descent.
 
    Parameters:
        y       : np.ndarray — time series observations
        epsilon : float      — convergence threshold
        alpha   : float      — learning rate
 
    Returns:
        a : float — estimated autoregressive coefficient ρ
        b : float — estimated intercept
    """
```
 
**Hyperparameters used:**
 
| Parameter | Value | Role |
|---|---|---|
| `alpha` | `0.01` | Learning rate |
| `epsilon` | `1e-9` | Convergence threshold |
| `max_iter` | `10 000` | Safety cap on iterations |
 
**Initialization:** `a₀ = 0`, `b₀ = 0`
 
---
 
## 📊 Results
 
The algorithm converges and outputs the estimated AR(1) equation for each series:
 
```
Estimation AR(1) Europe    : y_t = a * y_t-1 + b
Estimation AR(1) Etats-Unis: y_t = c * y_t-1 + d
Estimation AR(1) Chine     : y_t = e * y_t-1 + f
```
 
> Run the script to obtain the exact estimated coefficients on your dataset.
 
---
 
## 📁 Data Format
 
The input file `Data.csv` (semicolon-separated) must contain the following columns:
 
| Column | Description |
|---|---|
| `Date` | Observation date |
| `Eurozone` | Eurozone time series values |
| `USA` | US time series values |
| `China` | Chinese time series values |
 
---
 
## ⚠️ Notes
 
- The algorithm is **implemented from scratch** — no `statsmodels`, `sklearn` or any estimation library is used
- A **safety cap of 10,000 iterations** prevents infinite loops on non-converging configurations
- For highly persistent series (ρ ≈ 1), reducing `alpha` or increasing `epsilon` may be necessary
 
---
 
## 👤 Author
 
| Name | University |
|---|---|
| Arnaud Buccafurri | Paris 1 Panthéon-Sorbonne |
 
---
 
*M1 Économétrie-Statistiques — Université Paris 1 Panthéon-Sorbonne*
 
