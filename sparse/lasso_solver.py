from sklearn.linear_model import Lasso

def sparse_code(A, b):
    model = Lasso(alpha=0.01)
    model.fit(A, b)
    return model.coef_