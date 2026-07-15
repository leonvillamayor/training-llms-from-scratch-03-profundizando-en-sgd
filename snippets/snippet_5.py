for epoch in range(200):
    predicciones = modelo(X)                    # forward pass
    loss = loss_fn(predicciones, y)            # error
    optimizador.zero_grad()                    # limpia gradientes
    loss.backward()                            # calcula gradientes
    optimizador.step()                         # actualiza pesos con SGD

    if epoch % 20 == 0:
        print(f"epoch {epoch:3d}  loss={loss.item():.4f}")