# Assumes `current2`, `fit_ao`, `SGBEST`, `x`, and `y` are defined/imported in scope.
_, Ir, _ = current2()
S2b, rb, fitness, _, _, _, _, _ = fit_ao(SGBEST[0, :], Ir, x, y)
print(fitness)