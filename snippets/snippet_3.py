# Pseudocódigo de Adam (por parámetro)
m = beta1 * m + (1 - beta1) * g          # primer momento
v = beta2 * v + (1 - beta2) * g**2       # segundo momento
m_hat = m / (1 - beta1**t)
v_hat = v / (1 - beta2**t)
w = w - lr * m_hat / (sqrt(v_hat) + eps)